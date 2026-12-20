"""本机存在 BIDMC 时，通过真实服务入口与训练进程验证整条链路。"""

import os
import time
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from exp_agent import cli
from exp_agent.api.server import create_app
from exp_agent.config import load_config
from exp_agent.harness.llm_client import LLMResponse, ToolCall
from tests.test_harness_loop import FakeLLMClient


@pytest.mark.skipif(os.getenv("REA_TRAIN") != "1", reason="需要 BIDMC 训练数据")
def test_api_training(tmp_path, monkeypatch):
    # 1. 独立输出目录。固定模型响应，只运行 1 轮训练，禁用外部模型调用。
    base = load_config(load_env_file=False)
    cfg = replace(
        load_config(tmp_path, load_env_file=False),
        project_root=base.project_root,
        data_raw_dir=base.data_raw_dir,
        data_splits_dir=base.data_splits_dir,
    )
    fake = FakeLLMClient(
        [
            LLMResponse("", [ToolCall("once", "start_experiment", '{"epochs":1}')]),
            LLMResponse("ghost MAE=0.0000"),
        ]
    )
    monkeypatch.setattr(cli, "OpenAICompatibleLLMClient", lambda cfg: fake)
    with TestClient(create_app(cfg)) as client:
        item = client.post("/sessions", json={"goal": "验证调用", "budget": 1}).json()
        for _ in range(900):
            state = client.get("/sessions/" + item["id"]).json()
            if state["state"] in ("FAILED", "COMPLETED"):
                break
            time.sleep(0.2)
        # 2. 检查成绩来源和训练是否真实结束。
        assert state["state"] == "COMPLETED", state
        assert len(state["jobs"]) == 1 and state["jobs"][0]["status"] == "SUCCEEDED"
        assert (
            "ghost" not in state["answer"]
            and state["jobs"][0]["run_id"] in state["answer"]
        )
