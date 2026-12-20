"""交付回归，使用临时数据库和离线模型。"""

import json
import time
from threading import Event

import pytest
from fastapi.testclient import TestClient

from exp_agent.api.server import create_app
from exp_agent.config import load_config
from exp_agent.harness.context import compact, log_slice
from exp_agent.harness.guardrails import publish
from exp_agent.harness.jsonl_log import JsonlEventLogger
from exp_agent.harness.llm_client import LLMResponse, TokenUsage, ToolCall
from exp_agent.harness.loop import AgentLoop
from exp_agent.harness.tools import build_default_tool_registry
from tests.test_harness_loop import FakeLLMClient


def test_context(tmp_path):
    path = tmp_path / "train.log"
    path.write_text("loss\nabc\nloss2\n")
    assert log_slice(path, "LOSS", 1) == (3, 2, ["loss2"])
    msg = {
        "role": "tool",
        "tool_call_id": "a",
        "content": json.dumps({"ok": True, "data": {"lines": ["x" * 9000]}}),
    }
    new = compact([msg])[0]
    assert new["tool_call_id"] == "a" and len(new["content"]) < 4000 < len(
        msg["content"]
    )


@pytest.mark.parametrize(
    "change",
    [
        {"run_id": "ghost"},
        {"split_evaluated": "test"},
        {"status": "failed_diverged"},
        {"best_val_mae": float("nan")},
        {},
    ],
)
def test_finish(tmp_path, change):
    path = tmp_path / "exp"
    path.mkdir()
    m = {
        "run_id": "exp",
        "split_evaluated": "val",
        "status": "succeeded",
        "best_val_mae": 3,
        "best_val_rmse": 4,
        "best_epoch": 2,
    }
    (path / "metrics.json").write_text(json.dumps({**m, **change}))
    ok, answer = publish(tmp_path, ["exp"])
    assert ok == (not change)
    assert ("MAE=3.0000" in answer) == ok


@pytest.mark.parametrize("limit,expected", [(2, 1), (100, 3)])
def test_loop_guard(tmp_path, limit, expected):
    client = FakeLLMClient(
        [
            LLMResponse(
                "",
                [ToolCall(str(i), "inspect_logs", '{"run_id":"absent"}')],
                usage=TokenUsage(prompt_tokens=2),
            )
            for i in range(5)
        ]
    )
    reg, _ = build_default_tool_registry(load_config(tmp_path))
    loop = AgentLoop(
        client,
        reg,
        JsonlEventLogger(tmp_path / "l.jsonl", "s"),
        token_limit=limit,
        evidence_dir=tmp_path,
    )
    summary = loop.run(session_id="s", goal="g")
    assert client.call_count == expected and summary.status != "completed"


def test_approval_restart_and_queue(tmp_path):
    cfg = load_config(tmp_path)
    calls = []
    release = Event()
    started = Event()

    def run(req):
        calls.append(req["goal"])
        if req["goal"] == "fail":
            started.set()
            release.wait(3)
            raise ValueError()
        return 0

    with TestClient(create_app(cfg, run)) as client:
        item = client.post("/sessions", json={"goal": "ok", "budget": 6}).json()
        url = "/sessions/" + item["id"]
        assert item["state"] == "WAITING_APPROVAL" and not calls
        assert (
            client.post("/sessions", json={"goal": "x", "budget": 13}).status_code
            == 422
        )
    with TestClient(create_app(cfg, run)) as client:
        assert client.get(url).json()["state"] == "WAITING_APPROVAL"
        failed = client.post("/sessions", json={"goal": "fail"}).json()
        assert started.wait(3)
        assert client.post(url + "/approve").status_code == 200
        assert client.post(url + "/approve").status_code == 409
        assert calls == ["fail"]
        release.set()
        for _ in range(100):
            if client.get(url).json()["state"] == "COMPLETED":
                break
            time.sleep(0.02)
        assert client.get(url).json()["state"] == "COMPLETED"
        assert client.get("/sessions/" + failed["id"]).json()["state"] == "FAILED"
        assert calls == ["fail", "ok"]


def test_scope_and_sandbox_registration(tmp_path):
    from exp_agent.runtime.db import RuntimeDB
    from exp_agent.runtime.recovery import ManagedExperimentRuntime
    from exp_agent.runtime.runner_local import LocalSubprocessRunner

    cfg = load_config(tmp_path)
    cfg.ensure_runtime_dirs()
    db = RuntimeDB(cfg.db_path)
    runtime = ManagedExperimentRuntime(
        db=db,
        runner=LocalSubprocessRunner(tmp_path, cfg.experiments_dir),
        project_root=tmp_path,
        experiments_dir=cfg.experiments_dir,
    )
    reg, _ = build_default_tool_registry(
        cfg, managed_runtime=runtime, session_id="scope"
    )
    assert len(reg.tool_names()) == 7
    for name, args in [
        ("get_experiment_result", {"run_id": "other"}),
        ("start_experiment", {"resume": True, "run_id": "other"}),
        ("compare_experiments", {"run_ids": ["other", "new"]}),
    ]:
        assert reg.dispatch(name, args).error_type == "scope"
    assert not reg.dispatch(
        "run_sandboxed_analysis", {"code": "pass", "input_job_ids": ["other"]}
    ).ok
