"""S2-B 离线单元测试：验证 AgentLoop 多轮科研闭环、错参自纠错、双预算护栏、异常兜底与 CLI 轨迹回读。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from exp_agent import cli
from exp_agent.config import ProjectConfig, load_config
from exp_agent.harness.jsonl_log import JsonlEventLogger
from exp_agent.harness.llm_client import LLMResponse, TokenUsage, ToolCall
from exp_agent.harness.loop import AgentLoop
from exp_agent.harness.tools import build_default_tool_registry
from tests.test_harness_tools import FakeExperimentExecutor


class FakeLLMClient:
    """离线单测专用假 LLM：按预设剧本返回 LLMResponse 或抛出异常，并记录每轮收到的 messages。"""

    def __init__(self, script: list[LLMResponse | Exception]) -> None:
        self._script = list(script)
        self.received_messages: list[list[dict[str, Any]]] = []
        self.call_count = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        # 深拷贝当下上下文快照，便于测试断言每一轮发给模型的完整消息
        self.received_messages.append(copy.deepcopy(messages))
        if self.call_count >= len(self._script):
            raise AssertionError("FakeLLMClient 预设剧本已耗尽")
        item = self._script[self.call_count]
        self.call_count += 1
        if isinstance(item, Exception):
            raise item
        return item


def _make_cfg(tmp_path: Path) -> ProjectConfig:
    cfg = load_config(project_root=tmp_path, load_env_file=False)
    cfg.ensure_runtime_dirs()
    return cfg


def test_loop_completes_multi_turn_research_workflow_and_cli_inspect(tmp_path: Path) -> None:
    """验证完整 4 轮多工具调用闭环（含单轮并发两工具）、Token 累加、JSONL 完整性及 inspect-trace。"""
    cfg = _make_cfg(tmp_path)
    fake_exec = FakeExperimentExecutor()
    registry, toolkit = build_default_tool_registry(
        cfg, max_experiments=5, session_prefix="loop1", executor=fake_exec
    )
    log_path = cfg.exports_dir / "loop1.jsonl"
    logger = JsonlEventLogger(log_path=log_path, session_id="loop1")

    fake_llm = FakeLLMClient(
        [
            # 第 1 轮：启动基线实验
            LLMResponse(
                content="先运行默认基线实验。",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="start_experiment",
                        arguments_json=json.dumps({"run_id": "exp01", "lr": 1e-3, "epochs": 10}),
                    )
                ],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=300, completion_tokens=40, total_tokens=340, cache_hit_tokens=0),
                model="fake-model",
            ),
            # 第 2 轮：单轮同时查分受试者误差并启动滤波实验
            LLMResponse(
                content="查看分人误差并尝试开启带通滤波。",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="inspect_subject_errors",
                        arguments_json=json.dumps({"run_id": "exp01", "top_k": 2}),
                    ),
                    ToolCall(
                        id="c3",
                        name="start_experiment",
                        arguments_json=json.dumps(
                            {"run_id": "exp02", "lr": 5e-4, "epochs": 10, "filter_ppg": True}
                        ),
                    ),
                ],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=450, completion_tokens=60, total_tokens=510, cache_hit_tokens=256),
                model="fake-model",
            ),
            # 第 3 轮：横向对比两次实验
            LLMResponse(
                content="对比两次实验结果。",
                tool_calls=[
                    ToolCall(
                        id="c4",
                        name="compare_experiments",
                        arguments_json=json.dumps({"run_ids": ["exp01", "exp02"]}),
                    )
                ],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=600, completion_tokens=30, total_tokens=630, cache_hit_tokens=384),
                model="fake-model",
            ),
            # 第 4 轮：自然收敛输出报告
            LLMResponse(
                content="最终结论：推荐 exp02（filter_ppg=True，best_val_mae=2.9）。",
                tool_calls=[],
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=700, completion_tokens=50, total_tokens=750, cache_hit_tokens=512),
                model="fake-model",
            ),
        ]
    )

    observed_events: list[str] = []
    loop = AgentLoop(
        llm_client=fake_llm,
        registry=registry,
        event_sink=logger,
        max_steps=10,
        max_experiments=5,
        on_event=lambda etype, _payload: observed_events.append(etype),
    )

    summary = loop.run(
        goal="优化验证集 MAE",
        session_id="loop1",
        experiments_tracker=toolkit.experiments_started,
        log_path=log_path,
    )

    # 1. 验证汇总指标与 Token 累加
    assert summary.status == "completed"
    assert summary.steps_used == 4
    assert summary.tool_calls_count == 4
    assert summary.experiments_run == ["exp01", "exp02"]
    assert summary.total_prompt_tokens == 300 + 450 + 600 + 700
    assert summary.total_completion_tokens == 40 + 60 + 30 + 50
    assert summary.total_cache_hit_tokens == 256 + 384 + 512
    assert "exp02" in summary.final_answer

    # 2. 验证 JSONL 事件序号连续且与 on_event 回调一致
    events = logger.read_events()
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert [e["event_type"] for e in events] == observed_events
    assert events[0]["event_type"] == "session_started"
    assert events[-1]["event_type"] == "session_finished"

    # 3. 验证 CLI inspect-trace 可以正常读取该 JSONL 文件
    rc = cli.main(["inspect-trace", "--log-path", str(log_path)])
    assert rc == 0


def test_loop_recovers_from_validation_error_via_self_correction(tmp_path: Path) -> None:
    """验证模型第 1 轮传错参后，主循环把 validation_error 回灌 role='tool'，第 2 轮自动纠错成功。"""
    cfg = _make_cfg(tmp_path)
    registry, toolkit = build_default_tool_registry(
        cfg, max_experiments=3, session_prefix="fix", executor=FakeExperimentExecutor()
    )
    log_path = cfg.exports_dir / "fix.jsonl"
    logger = JsonlEventLogger(log_path=log_path, session_id="fix")

    fake_llm = FakeLLMClient(
        [
            # 第 1 轮：传负数 lr 与幻觉字段 optimizer
            LLMResponse(
                content="尝试非法参数。",
                tool_calls=[
                    ToolCall(
                        id="bad1",
                        name="start_experiment",
                        arguments_json=json.dumps({"lr": -0.5, "optimizer": "sgd"}),
                    )
                ],
                finish_reason="tool_calls",
            ),
            # 第 2 轮：修正为合法参数重新调用
            LLMResponse(
                content="根据报错修正参数后重试。",
                tool_calls=[
                    ToolCall(
                        id="good1",
                        name="start_experiment",
                        arguments_json=json.dumps({"run_id": "fixed_01", "lr": 1e-3, "epochs": 10}),
                    )
                ],
                finish_reason="tool_calls",
            ),
            # 第 3 轮：结束
            LLMResponse(
                content="修正后 fixed_01 已成功完成。",
                tool_calls=[],
                finish_reason="stop",
            ),
        ]
    )

    loop = AgentLoop(llm_client=fake_llm, registry=registry, event_sink=logger, max_steps=6)
    summary = loop.run(
        goal="测试错参自纠错",
        session_id="fix",
        experiments_tracker=toolkit.experiments_started,
        log_path=log_path,
    )

    assert summary.status == "completed"
    assert summary.experiments_run == ["fixed_01"]

    # 断言发给模型第 2 轮的最后一条消息确实是包含 validation_error 的 role='tool'
    turn2_last_msg = fake_llm.received_messages[1][-1]
    assert turn2_last_msg["role"] == "tool"
    assert turn2_last_msg["tool_call_id"] == "bad1"
    tool_payload = json.loads(turn2_last_msg["content"])
    assert tool_payload["ok"] is False
    assert tool_payload["error_type"] == "validation_error"


def test_loop_enforces_max_steps_and_experiment_budget_guards(tmp_path: Path) -> None:
    """验证最大步数护栏（max_steps_exceeded）与实验预算护栏（experiment_budget_exceeded）。"""
    # 场景 A：步数上限护栏
    cfg_a = _make_cfg(tmp_path / "case_a")
    reg_a, tk_a = build_default_tool_registry(cfg_a, executor=FakeExperimentExecutor())
    logger_a = JsonlEventLogger(cfg_a.exports_dir / "maxsteps.jsonl", session_id="maxsteps")

    looping_resp = LLMResponse(
        content="继续查状态。",
        tool_calls=[ToolCall(id="loop_tc", name="get_experiment_status", arguments_json='{"run_id": "x"}')],
        finish_reason="tool_calls",
    )
    loop_a = AgentLoop(
        llm_client=FakeLLMClient([looping_resp, looping_resp, looping_resp]),
        registry=reg_a,
        event_sink=logger_a,
        max_steps=3,
    )
    summary_a = loop_a.run("测试死循环保护", "maxsteps", experiments_tracker=tk_a.experiments_started)
    assert summary_a.status == "max_steps_exceeded"
    assert summary_a.steps_used == 3
    guards_a = [e for e in logger_a.read_events() if e["event_type"] == "budget_guard"]
    assert len(guards_a) == 1 and guards_a[0]["payload"]["reason"] == "max_steps_exceeded"

    # 场景 B：实验次数预算护栏
    cfg_b = _make_cfg(tmp_path / "case_b")
    reg_b, tk_b = build_default_tool_registry(
        cfg_b, max_experiments=1, session_prefix="b", executor=FakeExperimentExecutor()
    )
    logger_b = JsonlEventLogger(cfg_b.exports_dir / "budget.jsonl", session_id="budget")

    fake_llm_b = FakeLLMClient(
        [
            LLMResponse(
                content="第 1 次实验",
                tool_calls=[ToolCall(id="e1", name="start_experiment", arguments_json='{"run_id": "r1"}')],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="尝试超预算第 2 次实验",
                tool_calls=[ToolCall(id="e2", name="start_experiment", arguments_json='{"run_id": "r2"}')],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="预算已用尽，直接总结 r1。",
                tool_calls=[],
                finish_reason="stop",
            ),
        ]
    )
    loop_b = AgentLoop(
        llm_client=fake_llm_b,
        registry=reg_b,
        event_sink=logger_b,
        max_steps=5,
        max_experiments=1,
    )
    summary_b = loop_b.run("测试实验预算", "budget", experiments_tracker=tk_b.experiments_started)
    assert summary_b.status == "completed"
    assert summary_b.experiments_run == ["r1"]
    guards_b = [e for e in logger_b.read_events() if e["event_type"] == "budget_guard"]
    assert len(guards_b) == 1 and guards_b[0]["payload"]["reason"] == "experiment_budget_exceeded"


def test_loop_handles_llm_api_error_cleanly_without_losing_events(tmp_path: Path) -> None:
    """验证第 2 轮 LLM 接口抛异常时，不丢第 1 轮已写轨迹并正常落盘 session_error/session_finished。"""
    cfg = _make_cfg(tmp_path)
    registry, toolkit = build_default_tool_registry(cfg, executor=FakeExperimentExecutor())
    log_path = cfg.exports_dir / "err.jsonl"
    logger = JsonlEventLogger(log_path=log_path, session_id="err")

    fake_llm = FakeLLMClient(
        [
            LLMResponse(
                content="先查状态",
                tool_calls=[ToolCall(id="t1", name="get_experiment_status", arguments_json='{"run_id": "x"}')],
                finish_reason="tool_calls",
            ),
            RuntimeError("simulated network timeout"),
        ]
    )

    loop = AgentLoop(llm_client=fake_llm, registry=registry, event_sink=logger, max_steps=5)
    summary = loop.run("测试接口异常处理", "err", experiments_tracker=toolkit.experiments_started)

    assert summary.status == "error"
    assert summary.steps_used == 1
    assert summary.error_message is not None and "simulated network timeout" in summary.error_message

    event_types = [e["event_type"] for e in logger.read_events()]
    assert "tool_result" in event_types
    assert "session_error" in event_types
    assert event_types[-1] == "session_finished"
