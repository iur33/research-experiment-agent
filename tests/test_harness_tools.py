"""S2-A 离线单元测试：覆盖 Schema 校验、4 层分发拦截、6 个科研工具、预算守门与防泄漏边界。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from exp_agent.config import ProjectConfig, load_config
from exp_agent.harness.jsonl_log import JsonlEventLogger
from exp_agent.harness.llm_client import (
    LLMResponse,
    OpenAICompatibleLLMClient,
    TokenUsage,
    ToolCall,
)
from exp_agent.harness.schemas import StartExperimentArgs
from exp_agent.harness.tools import (
    ExecutionOutcome,
    SyncSubprocessExecutor,
    build_default_tool_registry,
)


def _make_test_config(tmp_path: Path) -> ProjectConfig:
    """在临时目录构造隔离的 ProjectConfig，不触碰真实仓库 runs/ 与 .env。"""
    cfg = load_config(project_root=tmp_path, load_env_file=False)
    cfg.ensure_runtime_dirs()
    return cfg


def _write_fake_run_artifacts(
    run_dir: Path,
    run_id: str,
    *,
    lr: float = 1e-3,
    filter_ppg: bool = False,
    best_val_mae: float | None = 3.5,
    status: str = "succeeded",
    diverged: bool = False,
    split_name: str = "val",
) -> None:
    """向临时实验目录写入标准的 S1 风格模拟产物，便于离线单测各只读工具。"""
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "lr": lr,
                "epochs": 10,
                "batch_size": 64,
                "hidden_channels": 32,
                "dropout": 0.1,
                "weight_decay": 1e-4,
                "filter_ppg": filter_ppg,
                "seed": 42,
                "window_sec": 8,
                "stride_sec": 4,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (run_dir / "metrics.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "status": status,
                "diverged": diverged,
                "divergence_reason": "第 1 轮训练 loss 出现 NaN/Inf" if diverged else None,
                "split_evaluated": split_name,
                "epochs_completed": 1 if diverged else 10,
                "target_epochs": 10,
                "resumed_from_epoch": None,
                "best_epoch": None if diverged else 8,
                "best_val_mae": best_val_mae,
                "best_val_rmse": None if best_val_mae is None else round(best_val_mae + 2.0, 4),
                "final_val_mae": best_val_mae,
                "final_val_rmse": None if best_val_mae is None else round(best_val_mae + 2.1, 4),
                "elapsed_sec": 12.34,
                "history": []
                if diverged
                else [
                    {
                        "epoch": 1,
                        "train_loss": 4.0,
                        "train_mae": 5.0,
                        "val_mae": 6.0,
                        "val_rmse": 8.0,
                    },
                    {
                        "epoch": 8,
                        "train_loss": 1.5,
                        "train_mae": 2.2,
                        "val_mae": best_val_mae,
                        "val_rmse": round((best_val_mae or 0.0) + 2.0, 4),
                    },
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    (run_dir / "subject_errors.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "split": split_name,
                "checkpoint": "best.pt",
                "subjects": [
                    {
                        "subject_id": "s_low",
                        "record_id": "bidmc_16",
                        "num_windows": 119,
                        "mae": 1.25,
                        "rmse": 1.9,
                        "mean_true_hr": 80.0,
                        "mean_pred_hr": 80.3,
                        "bias": 0.3,
                    },
                    {
                        "subject_id": "s_high",
                        "record_id": "bidmc_45",
                        "num_windows": 119,
                        "mae": 9.8,
                        "rmse": 10.6,
                        "mean_true_hr": 61.2,
                        "mean_pred_hr": 71.0,
                        "bias": 9.8,
                    },
                    {
                        "subject_id": "s_mid",
                        "record_id": "bidmc_41",
                        "num_windows": 119,
                        "mae": 6.4,
                        "rmse": 8.2,
                        "mean_true_hr": 79.1,
                        "mean_pred_hr": 82.8,
                        "bias": 3.7,
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (run_dir / "train.log").write_text(
        "\n".join(
            [
                f"[2026-11-28T07:00:00Z] 开始训练 | run_id={run_id} | lr={lr}",
                "[2026-11-28T07:00:05Z] Epoch 01/10 | train_loss=4.0000 | val_mae=6.0000 *最佳*",
                "[2026-11-28T07:00:10Z] 错误：模拟 NaN 警告"
                if diverged
                else "[2026-11-28T07:00:10Z] Epoch 08/10 | train_loss=1.5000 | val_mae=3.5000 *最佳*",
                f"[2026-11-28T07:00:12Z] 训练结束 | run_id={run_id} | status={status}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (ckpt_dir / "latest.pt").write_bytes(b"fake-latest")
    if not diverged:
        (ckpt_dir / "best.pt").write_bytes(b"fake-best")


class FakeExperimentExecutor:
    """离线测试专用假执行器：记录调用参数并写入模拟产物，不启动真实 PyTorch 进程。"""

    def __init__(self, *, diverge_when_lr_ge: float = 0.5) -> None:
        self.calls: list[tuple[str, StartExperimentArgs]] = []
        self.diverge_when_lr_ge = diverge_when_lr_ge

    def execute(
        self,
        run_id: str,
        args: StartExperimentArgs,
        run_dir: Path,
    ) -> ExecutionOutcome:
        self.calls.append((run_id, args))
        diverged = args.lr >= self.diverge_when_lr_ge
        _write_fake_run_artifacts(
            run_dir=run_dir,
            run_id=run_id,
            lr=args.lr,
            filter_ppg=args.filter_ppg,
            best_val_mae=None if diverged else (2.9 if args.filter_ppg else 3.6),
            status="failed_diverged" if diverged else "succeeded",
            diverged=diverged,
        )
        return ExecutionOutcome(
            exit_code=2 if diverged else 0,
            elapsed_sec=0.05,
            command=["fake-python", "worker/train_ppg_hr.py", "--run-id", run_id],
        )


def test_registry_exports_six_tools_and_excludes_test_eval(tmp_path: Path) -> None:
    """确认默认注册表严格包含 6 个科研工具、Schema 合规且绝不暴露 eval_test。"""
    cfg = _make_test_config(tmp_path)
    registry, _ = build_default_tool_registry(cfg, executor=FakeExperimentExecutor())

    expected = {
        "start_experiment",
        "get_experiment_status",
        "get_experiment_result",
        "inspect_logs",
        "inspect_subject_errors",
        "compare_experiments",
    }
    assert set(registry.tool_names()) == expected
    assert all("eval_test" not in name and "test" not in name for name in registry.tool_names())

    openai_tools = registry.openai_tools()
    assert len(openai_tools) == 6
    for tool_def in openai_tools:
        assert tool_def["type"] == "function"
        fn = tool_def["function"]
        assert fn["parameters"]["type"] == "object"
        assert fn["parameters"].get("additionalProperties") is False


def test_dispatch_intercepts_bad_tool_json_and_validation_errors(tmp_path: Path) -> None:
    """验证 4 层安全分发器能拦截未知工具、非法 JSON、越界参数、幻觉字段与路径穿越。"""
    cfg = _make_test_config(tmp_path)
    registry, _ = build_default_tool_registry(cfg, executor=FakeExperimentExecutor())

    # 1. 未知工具名
    r_unknown = registry.dispatch("eval_test_set", "{}")
    assert not r_unknown.ok and r_unknown.error_type == "unknown_tool"

    # 2. 非法 JSON 与非 dict 顶层
    r_bad_json = registry.dispatch("start_experiment", "{lr: 0.001")
    assert not r_bad_json.ok and r_bad_json.error_type == "invalid_json"

    r_list_json = registry.dispatch("start_experiment", "[1, 2, 3]")
    assert not r_list_json.ok and r_list_json.error_type == "invalid_json"

    # 3. 数值越界（lr <= 0, epochs > 30）
    r_range = registry.dispatch("start_experiment", json.dumps({"lr": -0.01, "epochs": 99}))
    assert not r_range.ok and r_range.error_type == "validation_error"
    assert "lr" in (r_range.error or "") and "epochs" in (r_range.error or "")

    # 4. 幻觉额外字段（extra='forbid'）
    r_extra = registry.dispatch("start_experiment", json.dumps({"optimizer": "sgd"}))
    assert not r_extra.ok and r_extra.error_type == "validation_error"

    # 5. 路径穿越 run_id
    r_escape = registry.dispatch("get_experiment_result", json.dumps({"run_id": "../../.env"}))
    assert not r_escape.ok and r_escape.error_type == "validation_error"

    # 6. resume=True 但未指定 run_id
    r_resume = registry.dispatch("start_experiment", json.dumps({"resume": True}))
    assert not r_resume.ok and r_resume.error_type == "validation_error"


def test_start_experiment_budget_overwrite_resume_and_divergence(tmp_path: Path) -> None:
    """验证预算守门、防误覆盖、续训前置检查与梯度发散回报。"""
    cfg = _make_test_config(tmp_path)
    fake_exec = FakeExperimentExecutor(diverge_when_lr_ge=0.5)
    registry, toolkit = build_default_tool_registry(
        cfg, max_experiments=2, session_prefix="s2test", executor=fake_exec
    )

    # 1. 第 1 次：省略 run_id 自动生成编号并正常成功
    res1 = registry.dispatch("start_experiment", json.dumps({"lr": 1e-3, "epochs": 10}))
    assert res1.ok and res1.data is not None
    assert res1.data["run_id"] == "s2test_exp01"
    assert res1.data["status"] == "succeeded"
    assert res1.data["budget_used"] == 1 and res1.data["budget_remaining"] == 1

    # 2. 尝试以 resume=False 重复使用已有 run_id：被拒且不扣预算
    res_dup = registry.dispatch(
        "start_experiment", json.dumps({"run_id": "s2test_exp01", "lr": 1e-3})
    )
    assert not res_dup.ok and res_dup.error_type == "already_exists"
    assert len(toolkit.experiments_started) == 1

    # 3. 尝试续训不存在的实验：被拒且不扣预算
    res_bad_resume = registry.dispatch(
        "start_experiment", json.dumps({"run_id": "missing_exp", "resume": True})
    )
    assert not res_bad_resume.ok and res_bad_resume.error_type == "not_found"
    assert len(toolkit.experiments_started) == 1

    # 4. 第 2 次：故意传入过大 lr 触发模拟梯度发散（exit_code=2）
    res2 = registry.dispatch(
        "start_experiment", json.dumps({"run_id": "div_run", "lr": 0.8, "epochs": 5})
    )
    assert res2.ok and res2.data is not None
    assert res2.data["status"] == "failed_diverged"
    assert res2.data["diverged"] is True
    assert res2.data["exit_code"] == 2
    assert "inspect_logs" in res2.data["hint"]
    assert res2.data["budget_remaining"] == 0

    # 5. 第 3 次：超出 max_experiments=2 预算上限，必须拒绝执行
    res3 = registry.dispatch("start_experiment", json.dumps({"lr": 5e-4}))
    assert not res3.ok and res3.error_type == "budget_exceeded"
    assert len(fake_exec.calls) == 2


def test_readonly_tools_and_val_split_guard(tmp_path: Path) -> None:
    """验证状态查询、结果读取、日志筛选、验证集分人误差防泄漏拦截与多实验排序对比。"""
    cfg = _make_test_config(tmp_path)
    registry, _ = build_default_tool_registry(cfg, executor=FakeExperimentExecutor())

    _write_fake_run_artifacts(
        cfg.experiments_dir / "exp_a", "exp_a", lr=1e-3, filter_ppg=False, best_val_mae=3.8
    )
    _write_fake_run_artifacts(
        cfg.experiments_dir / "exp_b", "exp_b", lr=5e-4, filter_ppg=True, best_val_mae=2.7
    )
    _write_fake_run_artifacts(
        cfg.experiments_dir / "exp_div",
        "exp_div",
        lr=0.9,
        best_val_mae=None,
        status="failed_diverged",
        diverged=True,
    )
    # 故意构造一个篡改为 test 分区的目录，验证安全拦截
    _write_fake_run_artifacts(
        cfg.experiments_dir / "exp_leaked",
        "exp_leaked",
        best_val_mae=2.1,
        split_name="test",
    )

    # 1. 状态查询与结果读取
    st = registry.dispatch("get_experiment_status", json.dumps({"run_id": "exp_a"}))
    assert st.ok and st.data is not None
    assert st.data["status"] == "succeeded" and st.data["has_best_checkpoint"] is True

    res = registry.dispatch("get_experiment_result", json.dumps({"run_id": "exp_b"}))
    assert res.ok and res.data is not None
    assert res.data["best_val_mae"] == 2.7
    assert res.data["config"]["filter_ppg"] is True

    # 2. 日志关键词检索与尾行截取
    logs = registry.dispatch(
        "inspect_logs", json.dumps({"run_id": "exp_div", "keyword": "nan", "tail_lines": 5})
    )
    assert logs.ok and logs.data is not None
    assert logs.data["matched_lines"] == 1
    assert "NaN" in logs.data["lines"][0]

    # 3. 分受试者误差：按 MAE 降序并截取 top_k
    se = registry.dispatch(
        "inspect_subject_errors", json.dumps({"run_id": "exp_a", "top_k": 2})
    )
    assert se.ok and se.data is not None
    assert se.data["split"] == "val"
    assert [row["subject_id"] for row in se.data["subjects"]] == ["s_high", "s_mid"]

    # 4. 防泄漏拦截：拒绝读取 split != 'val' 的结果与受试者误差
    se_leak = registry.dispatch("inspect_subject_errors", json.dumps({"run_id": "exp_leaked"}))
    assert not se_leak.ok and se_leak.error_type == "security_violation"

    res_leak = registry.dispatch("get_experiment_result", json.dumps({"run_id": "exp_leaked"}))
    assert not res_leak.ok and res_leak.error_type == "security_violation"

    # 5. 横向对比：按 best_val_mae 从低到高排序，发散与不存在的排在末尾
    cmp_res = registry.dispatch(
        "compare_experiments",
        json.dumps({"run_ids": ["exp_a", "exp_div", "exp_b", "exp_missing", "exp_a"]}),
    )
    assert cmp_res.ok and cmp_res.data is not None
    assert cmp_res.data["best_run_id"] == "exp_b"
    ordered_ids = [row["run_id"] for row in cmp_res.data["comparisons"]]
    assert ordered_ids[:2] == ["exp_b", "exp_a"]
    assert set(ordered_ids[2:]) == {"exp_div", "exp_missing"}


def test_subprocess_executor_sanitizes_env_and_builds_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """确认子进程执行器剥离全部敏感 API Key 且正确构造滤波与续训 CLI 参数。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-secret")

    executor = SyncSubprocessExecutor(project_root=tmp_path)
    env = executor._build_sanitized_env()
    assert "LLM_API_KEY" not in env
    assert "OPENAI_API_KEY" not in env
    assert "DEEPSEEK_API_KEY" not in env
    assert env["PYTHONIOENCODING"] == "utf-8"

    args = StartExperimentArgs(run_id="demo_01", lr=5e-4, epochs=12, filter_ppg=True, resume=True)
    cmd = executor.build_command("demo_01", args, tmp_path / "runs" / "demo_01")
    assert "--filter-ppg" in cmd
    assert "--resume" in cmd
    assert "--run-id" in cmd and "demo_01" in cmd


def test_jsonl_logger_monotonic_seq_and_llm_client_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 JSONL 追加日志序号连续性、重启续接以及 LLMResponse 辅助转换。"""
    log_path = tmp_path / "exports" / "sess_01.jsonl"
    logger1 = JsonlEventLogger(log_path=log_path, session_id="sess_01")
    e1 = logger1.append("session_started", {"goal": "improve mae"})
    e2 = logger1.append("tool_call", {"name": "start_experiment"})
    assert (e1["seq"], e2["seq"]) == (1, 2)

    # 重新打开同一日志文件时，seq 必须从 3 接着递增而非归零
    logger2 = JsonlEventLogger(log_path=log_path, session_id="sess_01")
    e3 = logger2.append("session_finished", {"status": "completed"})
    assert e3["seq"] == 3
    events = logger2.read_events()
    assert [e["seq"] for e in events] == [1, 2, 3]

    # 验证 LLMResponse 转换为标准 assistant 消息
    resp = LLMResponse(
        content="启动基线实验",
        tool_calls=[ToolCall(id="call_1", name="start_experiment", arguments_json="{}")],
        finish_reason="tool_calls",
        usage=TokenUsage(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            cache_hit_tokens=64,
        ),
        model="deepseek-flash",
    )
    msg = resp.to_assistant_message()
    assert msg["role"] == "assistant"
    assert msg["tool_calls"][0]["function"]["name"] == "start_experiment"

    # 验证未配置真实 Key 时拒绝初始化且报错不泄露密钥（先清理进程级环境变量防跨用例污染）
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    bad_cfg = _make_test_config(tmp_path)
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        OpenAICompatibleLLMClient(bad_cfg)
