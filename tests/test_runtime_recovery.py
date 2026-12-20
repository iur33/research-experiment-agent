"""Managed Runtime 持久化、幂等、进程防护与双类强杀恢复测试套件（S3）。

当前覆盖范围：
- S3-A（持久化与状态机底座）：
  1. SQLite WAL 模式、外键约束与四张权威表结构；
  2. 单一 ACID 事务异常回滚（杜绝状态表与事件表分裂）；
  3. `SqliteEventSink` 原子联动更新 `sessions` 与 `events`，以及 JSONL 可重复确定性导出；
  4. 双身份模型（`jobs` vs `job_attempts`）、Write-Ahead 预写、数据库级幂等唯一锁与请求指纹；
  5. 状态机非法迁移拦截（终态不可逆）。
- S3-B（L1 受控本地进程防护）：
  6. 目录/日志路径白名单拦截与敏感 API Key / Secret 环境变量脱敏；
  7. `(pid, process_create_time)` 复合指纹核验，模拟 Windows PID 复用绝不误判误杀；
  8. 超时自动递归强杀整棵进程树（含子进程派生的孙进程）；
  9. 按唯一 `run_dir` 跨重启扫描认领孤儿进程（覆盖崩溃点 A2）；
  10. 标准输出追加式文件重定向保留历次尝试日志。
- S3-C（Write-Ahead 幂等、双类强杀恢复与 Harness/CLI 端到端闭环）：
  11. 幂等键复用（优先于预算与防覆盖检查）、同键异参冲突拦截与独立新实验放行；
  12. 场景 A 刀口 A1（启动前崩溃）恢复与零重复启动；
  13. 场景 A 刀口 A2（已起进程写 PID 前崩溃）孤儿进程认领与零重复启动；
  14. 场景 A 刀口 A3（运行中崩溃）与 A4（落盘后写库前崩溃）恢复与零重复启动；
  15. 场景 B（训练子进程中途强杀 `--resume` 断点续训 + 梯度发散不续训 + 无断点崩溃）；
  16. 完整 `AgentLoop` 崩溃 + 两阶段恢复（Reconciliation + Event Replay）+ CLI 命令验证；
  17. 崩溃发生在最终报告落盘前时零额外 LLM 调用直接收尾。
"""

from __future__ import annotations

import copy
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import psutil
import pytest

from exp_agent.cli import main as cli_main
from exp_agent.config import ProjectConfig
from exp_agent.harness.jsonl_log import JsonlEventLogger
from exp_agent.harness.llm_client import LLMResponse, TokenUsage, ToolCall
from exp_agent.harness.loop import AgentLoop
from exp_agent.harness.tools import build_default_tool_registry
from exp_agent.runtime.db import RuntimeDB, SqliteEventSink
from exp_agent.runtime.models import (
    AttemptStatus,
    AttemptTrigger,
    JobStatus,
    SessionStatus,
    compute_request_fingerprint,
    derive_idempotency_key,
    validate_attempt_transition,
    validate_job_transition,
)
from exp_agent.runtime.recovery import ManagedExperimentRuntime, RecoveryManager
from exp_agent.runtime.runner_base import ProcessHandle, RunCommandSpec
from exp_agent.runtime.runner_local import LocalSubprocessRunner, read_log_tail


def test_db_init_wal_schema_and_foreign_keys(tmp_path: Path) -> None:
    """验证初始化后启用 WAL、四表齐备且外键约束生效（拒绝孤立事件）。"""
    db = RuntimeDB(tmp_path / "runtime.db")

    # 1. 核对 WAL 日志模式与四张权威表均已创建
    with db._read_connection() as conn:
        journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }

    assert str(journal_mode).lower() == "wal"
    assert {"sessions", "events", "jobs", "job_attempts"}.issubset(tables)

    # 2. 尝试向不存在的 session_id 直接插入事件，必须被外键约束拦截
    with pytest.raises(sqlite3.IntegrityError), db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO events (session_id, seq, ts_utc, event_type, payload_json)
            VALUES ('ghost_session', 1, '2026-12-01T00:00:00+00:00', 'test', '{}')
            """
        )


def test_transaction_atomicity_rollback_on_error(tmp_path: Path) -> None:
    """验证单一事务中途抛错时，状态更新与事件追加同步回滚、不留半截脏数据。"""
    db = RuntimeDB(tmp_path / "runtime.db")
    db.create_session(
        session_id="sess_atomic",
        goal="测试原子事务回滚",
        system_prompt="sys",
        model_id="deepseek-flash",
        max_experiments=5,
        max_steps=10,
        emit_started_event=True,
    )

    # 1. 模拟“先改 sessions 状态、再写 events 事件、提交前进程异常”的场景
    with pytest.raises(RuntimeError, match="simulated_crash"), db.transaction() as conn:
        conn.execute(
            "UPDATE sessions SET current_step = 99 WHERE session_id = ?",
            ("sess_atomic",),
        )
        db._insert_event_in_tx(
            conn,
            session_id="sess_atomic",
            event_type="llm_response",
            payload={"step": 99},
        )
        raise RuntimeError("simulated_crash")

    # 2. 回读确认两张表均回滚到事务前状态，绝无状态分裂
    sess = db.get_session("sess_atomic")
    events = db.get_session_events("sess_atomic")
    assert sess is not None
    assert sess.current_step == 0
    assert len(events) == 1
    assert events[0].event_type == "session_started"


def test_sqlite_event_sink_syncs_session_and_exports_compatible_jsonl(tmp_path: Path) -> None:
    """验证 SqliteEventSink 原子同步 sessions 统计，且导出的 JSONL 与 S2 完整兼容。"""
    db = RuntimeDB(tmp_path / "runtime.db")
    db.create_session(
        session_id="sess_export",
        goal="降低 BIDMC val_mae",
        system_prompt="sys_prompt_v1",
        model_id="deepseek-flash",
        max_experiments=5,
        max_steps=12,
        emit_started_event=False,
    )
    sink = SqliteEventSink(db=db, session_id="sess_export")

    # 1. 模拟 S2 AgentLoop 通过 EventSink 协议顺序写入完整会话事件
    sink.append("session_started", {"goal": "降低 BIDMC val_mae", "max_steps": 12})
    sink.append(
        "llm_response",
        {
            "step": 1,
            "content": "启动基线实验",
            "tool_calls": [],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 120,
                "total_tokens": 1120,
                "cache_hit_tokens": 768,
            },
        },
    )
    sink.append(
        "tool_call",
        {"step": 1, "tool_call_id": "call_1", "name": "start_experiment", "arguments_json": "{}"},
    )
    sink.append(
        "tool_result",
        {"step": 1, "tool_call_id": "call_1", "name": "start_experiment", "ok": True, "result": {}},
    )
    sink.append(
        "session_finished",
        {
            "status": "completed",
            "steps_used": 1,
            "tool_calls_count": 1,
            "total_prompt_tokens": 1000,
            "total_completion_tokens": 120,
            "total_cache_hit_tokens": 768,
            "final_answer": "最终验证集 MAE 为 3.16 bpm。",
        },
    )

    # 2. 核对 sessions 权威状态已在同事务中自动同步为 COMPLETED
    sess = db.get_session("sess_export")
    assert sess is not None
    assert sess.status == SessionStatus.COMPLETED
    assert sess.is_terminal is True
    assert sess.current_step == 1
    assert sess.tool_calls_count == 1
    assert sess.total_prompt_tokens == 1000
    assert sess.total_cache_hit_tokens == 768
    assert sess.final_answer == "最终验证集 MAE 为 3.16 bpm。"
    assert db.list_incomplete_sessions() == []

    # 3. 连续两次从 SQLite 导出 JSONL，验证幂等一致且 S2 JsonlEventLogger 可直接回读
    export_path = tmp_path / "exports" / "sess_export.jsonl"
    db.export_session_jsonl("sess_export", export_path)
    first_bytes = export_path.read_bytes()
    db.export_session_jsonl("sess_export", export_path)
    second_bytes = export_path.read_bytes()
    assert first_bytes == second_bytes

    exported_events = JsonlEventLogger(export_path, session_id="sess_export").read_events()
    assert [ev["seq"] for ev in exported_events] == [1, 2, 3, 4, 5]
    assert [ev["event_type"] for ev in exported_events] == [
        "session_started",
        "llm_response",
        "tool_call",
        "tool_result",
        "session_finished",
    ]
    assert set(exported_events[0].keys()) == {"seq", "ts_utc", "session_id", "event_type", "payload"}


def test_write_ahead_dual_identity_idempotency_and_attempts(tmp_path: Path) -> None:
    """验证 Write-Ahead 预写、数据库级幂等唯一锁以及 1 Job 对应多 Attempt 不重复扣预算。"""
    db = RuntimeDB(tmp_path / "runtime.db")
    db.create_session(
        session_id="sess_job",
        goal="测试双身份与幂等锁",
        system_prompt="sys",
        model_id="deepseek-flash",
        max_experiments=3,
        max_steps=10,
        emit_started_event=True,
    )

    # 1. 验证请求指纹顺序无关、忽略 idempotency_key，且参数不同时指纹必不同
    fp1 = compute_request_fingerprint({"lr": 1e-3, "epochs": 10, "idempotency_key": "k1"})
    fp2 = compute_request_fingerprint({"epochs": 10, "lr": 1e-3, "idempotency_key": "k2"})
    fp3 = compute_request_fingerprint({"lr": 5e-4, "epochs": 10})
    assert fp1 == fp2
    assert fp1 != fp3
    assert derive_idempotency_key(None, "call_abc") == "tc:call_abc"
    assert derive_idempotency_key("exp_custom", "call_abc") == "exp_custom"

    # 2. Write-Ahead 预写 Job + Attempt #1 (PREPARING, pid=None)
    run_dir = tmp_path / "experiments" / "exp01"
    job, att1 = db.create_job_and_preparing_attempt(
        session_id="sess_job",
        run_id="exp01",
        idempotency_key="tc:call_001",
        request_fingerprint=fp1,
        config={"lr": 1e-3, "epochs": 10},
        run_dir=run_dir,
        command=["python", "worker/train_ppg_hr.py", "--run-id", "exp01"],
        stdout_log_path=run_dir / "runner_stdout.log",
        stderr_log_path=run_dir / "runner_stderr.log",
        tool_call_id="call_001",
    )
    assert job.status == JobStatus.PENDING
    assert att1.attempt_no == 1
    assert att1.status == AttemptStatus.PREPARING
    assert att1.pid is None
    assert db.count_session_jobs("sess_job") == 1

    # 3. 同一会话内重复插入相同 idempotency_key 必须被 SQLite UNIQUE 约束拒绝
    with pytest.raises(sqlite3.IntegrityError):
        db.create_job_and_preparing_attempt(
            session_id="sess_job",
            run_id="exp01_dup",
            idempotency_key="tc:call_001",
            request_fingerprint=fp1,
            config={"lr": 1e-3, "epochs": 10},
            run_dir=tmp_path / "experiments" / "exp01_dup",
            command=["python", "worker/train_ppg_hr.py"],
            stdout_log_path=run_dir / "runner_stdout.log",
            stderr_log_path=run_dir / "runner_stderr.log",
        )

    # 4. 模拟 Attempt #1 启动并记录 PID+创建时间 -> 中途强杀 -> Attempt #2 带 --resume 续训成功
    job, att1 = db.mark_attempt_running(att1.attempt_id, pid=12345, process_create_time=1700000000.5)
    assert job.status == JobStatus.RUNNING
    assert att1.pid == 12345
    assert att1.process_create_time == pytest.approx(1700000000.5)

    att1_ended = db.mark_attempt_ended(
        att1.attempt_id,
        status=AttemptStatus.INTERRUPTED,
        exit_code=1,
        error_message="训练进程在第 5 轮被外部强杀",
        checkpoint_path=str(run_dir / "checkpoints" / "latest.pt"),
    )
    assert att1_ended.status == AttemptStatus.INTERRUPTED

    job, att2 = db.create_next_attempt(
        job.job_id,
        trigger_reason=AttemptTrigger.CHECKPOINT_RESUME,
        is_resume=True,
        command=["python", "worker/train_ppg_hr.py", "--run-id", "exp01", "--resume"],
        stdout_log_path=run_dir / "runner_stdout.log",
        stderr_log_path=run_dir / "runner_stderr.log",
        resumed_from_checkpoint=str(run_dir / "checkpoints" / "latest.pt"),
        resumed_from_epoch=5,
    )
    assert job.attempt_count == 2
    assert att2.attempt_no == 2
    assert att2.is_resume is True
    assert att2.resumed_from_epoch == 5

    db.mark_attempt_running(att2.attempt_id, pid=23456, process_create_time=1700000025.25)
    final_job = db.finalize_job(
        job.job_id,
        job_status=JobStatus.SUCCEEDED,
        attempt_id=att2.attempt_id,
        attempt_status=AttemptStatus.SUCCEEDED,
        exit_code=0,
        metrics_path=str(run_dir / "metrics.json"),
    )

    # 5. 验证 2 次物理尝试仍只占 1 次逻辑实验预算，且审计链完整
    assert final_job.status == JobStatus.SUCCEEDED
    assert db.count_session_jobs("sess_job") == 1
    assert db.list_incomplete_jobs("sess_job") == []
    attempts = db.list_job_attempts(job.job_id)
    assert [a.attempt_no for a in attempts] == [1, 2]
    assert [a.status for a in attempts] == [AttemptStatus.INTERRUPTED, AttemptStatus.SUCCEEDED]


def test_state_machine_rejects_illegal_transitions(tmp_path: Path) -> None:
    """验证终态 Job 与终态 Attempt 不可逆，且超过 max_attempts 时拒绝再建新尝试。"""
    with pytest.raises(ValueError, match="非法的 Job 状态迁移"):
        validate_job_transition(JobStatus.SUCCEEDED, JobStatus.RUNNING)
    with pytest.raises(ValueError, match="非法的 Attempt 状态迁移"):
        validate_attempt_transition(AttemptStatus.INTERRUPTED, AttemptStatus.RUNNING)

    db = RuntimeDB(tmp_path / "runtime.db")
    db.create_session(
        session_id="sess_limit",
        goal="测试重试上限",
        system_prompt="sys",
        model_id="deepseek-flash",
        max_experiments=3,
        max_steps=10,
    )
    run_dir = tmp_path / "experiments" / "exp_lim"
    job, att1 = db.create_job_and_preparing_attempt(
        session_id="sess_limit",
        run_id="exp_lim",
        idempotency_key="k_lim",
        request_fingerprint="fp",
        config={},
        run_dir=run_dir,
        command=["python", "worker/train_ppg_hr.py"],
        stdout_log_path=run_dir / "out.log",
        stderr_log_path=run_dir / "err.log",
        max_attempts=1,
    )

    # 1. max_attempts=1 时尝试创建第 2 次尝试必须被拒绝
    with pytest.raises(ValueError, match="最大尝试次数上限"):
        db.create_next_attempt(
            job.job_id,
            trigger_reason=AttemptTrigger.CHECKPOINT_RESUME,
            is_resume=True,
            command=["python", "worker/train_ppg_hr.py", "--resume"],
            stdout_log_path=run_dir / "out.log",
            stderr_log_path=run_dir / "err.log",
        )

    # 2. 作业终态后不可再次 finalize 或回退为 RUNNING
    db.finalize_job(
        job.job_id,
        job_status=JobStatus.FAILED,
        attempt_id=att1.attempt_id,
        attempt_status=AttemptStatus.FAILED,
        failure_kind="process_crashed",
    )
    with pytest.raises(ValueError, match="非法的 Job 状态迁移"):
        db.finalize_job(job.job_id, job_status=JobStatus.SUCCEEDED)


# ======================================================================
# S3-B：L1 受控本地子进程防护（LocalSubprocessRunner）测试
# ======================================================================


def test_local_runner_rejects_escaped_paths_and_sanitizes_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证路径越界拦截与敏感环境变量脱敏（绝不向训练子进程透传 API Key）。"""
    project_root = tmp_path / "proj"
    runs_dir = project_root / "runs" / "experiments"
    outside_dir = tmp_path / "outside"
    project_root.mkdir(parents=True)
    runs_dir.mkdir(parents=True)
    outside_dir.mkdir(parents=True)

    runner = LocalSubprocessRunner(project_root=project_root, allowed_runs_dir=runs_dir)
    valid_run_dir = runs_dir / "exp_env"

    # 1. 工作目录越界、实验目录越界、日志路径越界均必须被拒绝
    with pytest.raises(ValueError, match="工作目录越界拦截"):
        runner.start(
            RunCommandSpec(
                command=[sys.executable, "-c", "print(1)"],
                cwd=outside_dir,
                run_dir=valid_run_dir,
                stdout_log_path=valid_run_dir / "out.log",
                stderr_log_path=valid_run_dir / "err.log",
            )
        )

    with pytest.raises(ValueError, match="实验目录越界拦截"):
        runner.start(
            RunCommandSpec(
                command=[sys.executable, "-c", "print(1)"],
                cwd=project_root,
                run_dir=outside_dir / "evil",
                stdout_log_path=outside_dir / "evil" / "out.log",
                stderr_log_path=outside_dir / "evil" / "err.log",
            )
        )

    with pytest.raises(ValueError, match="日志路径越界拦截"):
        runner.start(
            RunCommandSpec(
                command=[sys.executable, "-c", "print(1)"],
                cwd=project_root,
                run_dir=valid_run_dir,
                stdout_log_path=project_root / ".env",
                stderr_log_path=valid_run_dir / "err.log",
            )
        )

    # 2. 注入敏感环境变量并额外通过 extra_env 夹带，验证子进程完全不可见
    monkeypatch.setenv("LLM_API_KEY", "sk-top-secret")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-secret")
    monkeypatch.setenv("MY_CUSTOM_SECRET", "hidden-val")

    env_dump_code = (
        "import json, os; "
        "keys = ['LLM_API_KEY', 'DEEPSEEK_API_KEY', 'MY_CUSTOM_SECRET', "
        "'SMUGGLED_API_KEY', 'SAFE_TAG']; "
        "print(json.dumps({k: os.environ.get(k) for k in keys}))"
    )
    handle = runner.start(
        RunCommandSpec(
            command=[sys.executable, "-c", env_dump_code],
            cwd=project_root,
            run_dir=valid_run_dir,
            stdout_log_path=valid_run_dir / "runner_stdout.log",
            stderr_log_path=valid_run_dir / "runner_stderr.log",
            extra_env={"SMUGGLED_API_KEY": "nope", "SAFE_TAG": "allowed_val"},
        )
    )
    status = runner.wait(handle, timeout_sec=10.0, poll_interval_sec=0.05)

    assert status.alive is False
    assert status.exit_code == 0
    assert status.timed_out is False

    observed = json.loads(read_log_tail(handle.stdout_log_path, max_lines=5))
    assert observed["LLM_API_KEY"] is None
    assert observed["DEEPSEEK_API_KEY"] is None
    assert observed["MY_CUSTOM_SECRET"] is None
    assert observed["SMUGGLED_API_KEY"] is None
    assert observed["SAFE_TAG"] == "allowed_val"


def test_local_runner_pid_create_time_prevents_reuse_misidentification(tmp_path: Path) -> None:
    """验证 (pid, process_create_time) 复合指纹：模拟 Windows PID 复用绝不误判存活更绝不误杀。"""
    project_root = tmp_path / "proj"
    runs_dir = project_root / "runs" / "experiments"
    project_root.mkdir(parents=True)
    runs_dir.mkdir(parents=True)

    run_dir = runs_dir / "exp_pid"
    runner = LocalSubprocessRunner(project_root=project_root, allowed_runs_dir=runs_dir)
    handle = runner.start(
        RunCommandSpec(
            command=[sys.executable, "-c", "import time; time.sleep(30)"],
            cwd=project_root,
            run_dir=run_dir,
            stdout_log_path=run_dir / "runner_stdout.log",
            stderr_log_path=run_dir / "runner_stderr.log",
        )
    )

    try:
        # 1. 新建独立 Runner 模拟“Agent 进程重启后内存清空”的跨进程核查
        restarted_runner = LocalSubprocessRunner(
            project_root=project_root, allowed_runs_dir=runs_dir
        )
        real_status = restarted_runner.inspect(handle)
        assert real_status.alive is True
        assert real_status.identity_mismatch is False

        # 2. 构造相同 PID 但不同 process_create_time 的假句柄（模拟 OS 复用该 PID 给无辜进程）
        reused_handle = ProcessHandle(
            pid=handle.pid,
            process_create_time=handle.process_create_time - 120.0,
            command=handle.command,
            run_dir=handle.run_dir,
            stdout_log_path=handle.stdout_log_path,
            stderr_log_path=handle.stderr_log_path,
            started_at_utc=handle.started_at_utc,
        )
        reused_status = restarted_runner.inspect(reused_handle)
        assert reused_status.alive is False
        assert reused_status.identity_mismatch is True
        assert reused_status.status_label == "pid_reused"

        # 3. 尝试 terminate 假句柄必须拒绝执行（返回 False），且原进程安然无恙
        assert restarted_runner.terminate(reused_handle) is False
        assert restarted_runner.is_same_process(handle.pid, handle.process_create_time) is True
    finally:
        # 4. 使用真实句柄清理测试子进程并确认彻底退出
        assert runner.terminate(handle, grace_sec=2.0) is True
        assert runner.is_same_process(handle.pid, handle.process_create_time) is False


def test_local_runner_timeout_kills_process_tree(tmp_path: Path) -> None:
    """验证超时自动触发进程树递归强杀（连同子进程派生的孙进程一起清理干净）。"""
    project_root = tmp_path / "proj"
    runs_dir = project_root / "runs" / "experiments"
    project_root.mkdir(parents=True)
    runs_dir.mkdir(parents=True)

    run_dir = runs_dir / "exp_timeout"
    run_dir.mkdir(parents=True)
    grandchild_meta = run_dir / "grandchild.json"

    # 父测试脚本启动一个睡眠孙进程并把孙进程的 (pid, create_time) 落盘供断言
    script = project_root / "spawn_tree.py"
    script.write_text(
        "\n".join(
            [
                "import json, subprocess, sys, time, psutil",
                "from pathlib import Path",
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])",
                "ct = psutil.Process(child.pid).create_time()",
                (
                    f"Path({str(grandchild_meta)!r}).write_text("
                    "json.dumps({'pid': child.pid, 'ct': ct}), encoding='utf-8')"
                ),
                "time.sleep(60)",
            ]
        ),
        encoding="utf-8",
    )

    runner = LocalSubprocessRunner(project_root=project_root, allowed_runs_dir=runs_dir)
    handle = runner.start(
        RunCommandSpec(
            command=[sys.executable, str(script)],
            cwd=project_root,
            run_dir=run_dir,
            stdout_log_path=run_dir / "runner_stdout.log",
            stderr_log_path=run_dir / "runner_stderr.log",
            timeout_sec=2,
        )
    )

    # 1. 等待孙进程落盘后再触发短超时，确保测试真正覆盖双层进程树
    deadline = time.monotonic() + 5.0
    while not grandchild_meta.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert grandchild_meta.exists(), "测试脚本未能在预期时间内启动孙进程"
    gc_info = json.loads(grandchild_meta.read_text(encoding="utf-8"))

    try:
        status = runner.wait(handle, timeout_sec=0.4, poll_interval_sec=0.05)
        assert status.alive is False
        assert status.timed_out is True
        assert status.status_label == "timed_out"

        # 2. 核验子进程与孙进程均已彻底终止
        assert runner.is_same_process(handle.pid, handle.process_create_time) is False
        assert runner.is_same_process(int(gc_info["pid"]), float(gc_info["ct"])) is False
    finally:
        # 极端情况下兜底清理，防止测试机残留后台进程
        try:
            ps_gc = psutil.Process(int(gc_info["pid"]))
            if abs(ps_gc.create_time() - float(gc_info["ct"])) <= 0.5:
                ps_gc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def test_local_runner_find_orphaned_process_adopts_live_worker(tmp_path: Path) -> None:
    """验证崩溃点 A2（已起进程但写 PID 前崩溃）：跨重启按唯一 run_dir 扫描认领孤儿进程。"""
    project_root = tmp_path / "proj"
    runs_dir = project_root / "runs" / "experiments"
    project_root.mkdir(parents=True)
    runs_dir.mkdir(parents=True)

    run_dir = runs_dir / "exp_orphan_a2"
    worker_script = project_root / "fake_train_ppg_hr.py"
    worker_script.write_text("import time; time.sleep(30)\n", encoding="utf-8")

    # 1. 原 Runner 启动带有 --output-dir <run_dir> 的进程（模拟未写 PID 即崩）
    old_runner = LocalSubprocessRunner(project_root=project_root, allowed_runs_dir=runs_dir)
    started_ts = time.time()
    real_handle = old_runner.start(
        RunCommandSpec(
            command=[sys.executable, str(worker_script), "--output-dir", str(run_dir)],
            cwd=project_root,
            run_dir=run_dir,
            stdout_log_path=run_dir / "runner_stdout.log",
            stderr_log_path=run_dir / "runner_stderr.log",
        )
    )

    try:
        # 2. 全新 Runner 模拟重启后失忆状态，凭 run_dir 精准扫描认领该活进程
        new_runner = LocalSubprocessRunner(project_root=project_root, allowed_runs_dir=runs_dir)
        adopted = new_runner.find_orphaned_process(
            run_dir,
            command_hint="fake_train_ppg_hr.py",
            created_after_ts=started_ts,
        )
        assert adopted is not None
        assert adopted.pid == real_handle.pid
        assert abs(adopted.process_create_time - real_handle.process_create_time) <= 0.5

        # 3. 验证通过认领句柄可以正常结束进程
        assert new_runner.terminate(adopted, grace_sec=2.0) is True
        assert new_runner.inspect(adopted).alive is False
    finally:
        old_runner.terminate(real_handle, grace_sec=2.0)


def test_local_runner_appends_logs_across_multiple_attempts(tmp_path: Path) -> None:
    """验证追加式文件重定向：同一实验目录多次尝试（续训）不覆盖前序 stdout/stderr 日志。"""
    project_root = tmp_path / "proj"
    runs_dir = project_root / "runs" / "experiments"
    project_root.mkdir(parents=True)
    runs_dir.mkdir(parents=True)

    run_dir = runs_dir / "exp_logs"
    out_log = run_dir / "runner_stdout.log"
    err_log = run_dir / "runner_stderr.log"
    runner = LocalSubprocessRunner(project_root=project_root, allowed_runs_dir=runs_dir)

    for attempt_no in (1, 2):
        h = runner.start(
            RunCommandSpec(
                command=[sys.executable, "-c", f"print('attempt_{attempt_no}_line')"],
                cwd=project_root,
                run_dir=run_dir,
                stdout_log_path=out_log,
                stderr_log_path=err_log,
            )
        )
        res = runner.wait(h, timeout_sec=10.0, poll_interval_sec=0.05)
        assert res.exit_code == 0

    content = out_log.read_text(encoding="utf-8")
    assert "attempt_1_line" in content
    assert "attempt_2_line" in content


# ======================================================================
# S3-C：Write-Ahead 幂等、四大崩溃刀口恢复、断点续训与 AgentLoop/CLI 端到端测试
# ======================================================================


class _SimulatedCrashError(BaseException):
    """用于生命周期断点钩子精准模拟进程强杀的测试专用异常（继承 BaseException 穿透工具层兜底）。"""


class _ScriptedLLMClient:
    """离线剧本式 FakeLLMClient：记录每轮收到的 messages 深拷贝并按序返回预设回复。"""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        del tools, temperature
        self.calls.append(copy.deepcopy(messages))
        if not self._responses:
            raise AssertionError("ScriptedLLMClient 收到了超出预期的额外 LLM 调用")
        return self._responses.pop(0)


def _write_mock_train_worker(project_root: Path) -> Path:
    """在测试项目内写入轻量高速训练模拟脚本，完整复刻 train_ppg_hr.py 的产物与 --resume 契约。"""
    script = project_root / "mock_train_worker.py"
    code = '''import argparse, json, os, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--run-id', required=True)
p.add_argument('--epochs', type=int, default=6)
p.add_argument('--checkpoint-every', type=int, default=2)
p.add_argument('--output-dir', type=Path, required=True)
p.add_argument('--resume', action='store_true')
p.add_argument('--sleep-sec', type=float, default=0.05)
p.add_argument('--crash-first-at-epoch', type=int, default=0)
p.add_argument('--crash-no-ckpt', action='store_true')
p.add_argument('--diverge', action='store_true')
p.add_argument('--mae', type=float, default=3.21)
args = p.parse_args()

run_dir = args.output_dir
ckpt_dir = run_dir / 'checkpoints'
ckpt_dir.mkdir(parents=True, exist_ok=True)
counter_file = run_dir / 'launch_counter.txt'
prev_launches = int(counter_file.read_text(encoding='utf-8').strip()) if counter_file.exists() else 0
launch_no = prev_launches + 1
counter_file.write_text(str(launch_no), encoding='utf-8')

(run_dir / 'config.json').write_text(
    json.dumps({'run_id': args.run_id, 'epochs': args.epochs, 'lr': 0.001}),
    encoding='utf-8',
)
with (run_dir / 'train.log').open('a', encoding='utf-8') as f:
    f.write(f'launch={launch_no} resume={args.resume}\\n')

if args.crash_no_ckpt:
    raise SystemExit(1)

if args.diverge:
    metrics = {
        'run_id': args.run_id, 'status': 'failed_diverged', 'diverged': True,
        'divergence_reason': '第 1 轮训练 loss 出现 NaN/Inf', 'split_evaluated': 'val',
        'epochs_completed': 0, 'target_epochs': args.epochs, 'resumed_from_epoch': None,
        'best_epoch': None, 'best_val_mae': None, 'best_val_rmse': None,
        'final_val_mae': None, 'final_val_rmse': None, 'elapsed_sec': 0.05, 'history': [],
    }
    (run_dir / 'metrics.json').write_text(json.dumps(metrics), encoding='utf-8')
    raise SystemExit(2)

latest_ckpt = ckpt_dir / 'latest.pt'
start_epoch = 1
resumed_from = None
history = []
if args.resume and latest_ckpt.exists():
    ckpt = json.loads(latest_ckpt.read_text(encoding='utf-8'))
    resumed_from = int(ckpt['epoch'])
    start_epoch = resumed_from + 1
    history = list(ckpt.get('history', []))

for ep in range(start_epoch, args.epochs + 1):
    time.sleep(args.sleep_sec)
    history.append({'epoch': ep, 'val_mae': round(args.mae + 0.1 * (args.epochs - ep), 4)})
    if ep % args.checkpoint_every == 0 or ep == args.epochs:
        tmp = latest_ckpt.with_suffix('.pt.tmp')
        tmp.write_text(json.dumps({'epoch': ep, 'history': history}), encoding='utf-8')
        os.replace(tmp, latest_ckpt)
    if args.crash_first_at_epoch > 0 and launch_no == 1 and ep == args.crash_first_at_epoch:
        raise SystemExit(1)

metrics = {
    'run_id': args.run_id, 'status': 'succeeded', 'diverged': False,
    'divergence_reason': None, 'split_evaluated': 'val',
    'epochs_completed': args.epochs, 'target_epochs': args.epochs,
    'resumed_from_epoch': resumed_from, 'best_epoch': args.epochs,
    'best_val_mae': args.mae, 'best_val_rmse': round(args.mae + 1.5, 4),
    'final_val_mae': args.mae, 'final_val_rmse': round(args.mae + 1.5, 4),
    'elapsed_sec': 0.1, 'history': history,
}
tmp_m = (run_dir / 'metrics.json').with_suffix('.json.tmp')
tmp_m.write_text(json.dumps(metrics), encoding='utf-8')
os.replace(tmp_m, run_dir / 'metrics.json')
(run_dir / 'subject_errors.json').write_text(
    json.dumps({'run_id': args.run_id, 'split': 'val', 'subjects': []}),
    encoding='utf-8',
)
'''
    script.write_text(code, encoding="utf-8")
    return script


def _make_test_config(tmp_path: Path) -> ProjectConfig:
    """构造指向 tmp_path 的隔离 ProjectConfig。"""
    root = (tmp_path / "proj").resolve()
    runs_dir = root / "runs"
    cfg = ProjectConfig(
        project_root=root,
        data_raw_dir=root / "data" / "raw" / "bidmc",
        data_splits_dir=root / "data" / "splits",
        runs_dir=runs_dir,
        db_path=runs_dir / "runtime.db",
        exports_dir=runs_dir / "exports",
        experiments_dir=runs_dir / "experiments",
        sandbox_artifacts_dir=runs_dir / "sandbox_artifacts",
        llm_api_key="test-key",
        llm_base_url="https://api.deepseek.com",
        llm_model_id="deepseek-flash",
        llm_timeout=30,
        max_experiments_per_session=5,
        max_agent_steps=10,
    )
    cfg.ensure_runtime_dirs()
    return cfg


def _make_mock_command_builder(
    worker_script: Path,
    *,
    sleep_sec: float = 0.03,
    crash_first_at_epoch: int = 0,
    crash_no_ckpt: bool = False,
    diverge: bool = False,
    mae: float = 3.21,
):
    """构造给 ManagedExperimentRuntime 使用的高速 mock 训练命令工厂。"""

    def _builder(
        run_id: str,
        config: dict[str, Any],
        run_dir: Path,
        force_resume: bool,
    ) -> list[str]:
        cmd = [
            sys.executable,
            str(worker_script),
            "--run-id",
            run_id,
            "--epochs",
            str(config.get("epochs", 4)),
            "--checkpoint-every",
            str(config.get("checkpoint_every", 2)),
            "--output-dir",
            str(run_dir),
            "--sleep-sec",
            str(sleep_sec),
            "--mae",
            str(mae),
        ]
        if force_resume or bool(config.get("resume", False)):
            cmd.append("--resume")
        if crash_first_at_epoch > 0:
            cmd.extend(["--crash-first-at-epoch", str(crash_first_at_epoch)])
        if crash_no_ckpt:
            cmd.append("--crash-no-ckpt")
        if diverge:
            cmd.append("--diverge")
        return cmd

    return _builder


def _read_launch_count(run_dir: Path) -> int:
    counter = run_dir / "launch_counter.txt"
    return int(counter.read_text(encoding="utf-8").strip()) if counter.exists() else 0


def test_idempotent_reuse_and_conflict_rejection_with_budget_preservation(tmp_path: Path) -> None:
    """验证幂等查重先于预算与防覆盖检查、同键同参零重跑复用、同键异参拦截、异键同参放行。"""
    cfg = _make_test_config(tmp_path)
    worker = _write_mock_train_worker(cfg.project_root)
    db = RuntimeDB(cfg.db_path)
    db.create_session(
        session_id="sess_idem",
        goal="幂等测试",
        system_prompt="sys",
        model_id="deepseek-flash",
        max_experiments=2,
        max_steps=10,
    )
    runner = LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir)
    runtime = ManagedExperimentRuntime(
        db=db,
        runner=runner,
        project_root=cfg.project_root,
        experiments_dir=cfg.experiments_dir,
        poll_interval_sec=0.05,
        command_builder=_make_mock_command_builder(worker),
        command_hint="mock_train_worker.py",
    )
    registry, _ = build_default_tool_registry(
        cfg=cfg,
        max_experiments=1,  # 故意设预算=1，检验第 1 次跑满后同键重放绝不误报 budget_exceeded
        session_prefix="sess_idem",
        managed_runtime=runtime,
        session_id="sess_idem",
    )

    # 1. 首次提交：实际启动 1 次，占 1 次预算
    r1 = registry.dispatch(
        "start_experiment",
        {"run_id": "exp_a", "lr": 1e-3, "epochs": 4, "idempotency_key": "k_exp_a"},
    )
    assert r1.ok is True
    assert r1.data is not None
    assert r1.data["reused"] is False
    assert r1.data["budget_used"] == 1
    assert _read_launch_count(cfg.experiments_dir / "exp_a") == 1

    # 2. 同键同参再次提交（此时预算已满且 config.json 已存在）：必须命中幂等复用、0 重复启动！
    r2 = registry.dispatch(
        "start_experiment",
        {"run_id": "exp_a", "lr": 1e-3, "epochs": 4, "idempotency_key": "k_exp_a"},
    )
    assert r2.ok is True
    assert r2.data is not None
    assert r2.data["reused"] is True
    assert r2.data["job_id"] == r1.data["job_id"]
    assert r2.data["budget_used"] == 1
    assert _read_launch_count(cfg.experiments_dir / "exp_a") == 1

    # 3. 同键异参提交：必须被请求指纹拦为 idempotency_conflict
    r3 = registry.dispatch(
        "start_experiment",
        {"run_id": "exp_a", "lr": 5e-4, "epochs": 4, "idempotency_key": "k_exp_a"},
    )
    assert r3.ok is False
    assert r3.error_type == "idempotency_conflict"
    assert _read_launch_count(cfg.experiments_dir / "exp_a") == 1

    # 4. 扩预算到 2 后，用不同幂等键提交相同超参 -> 允许作为独立新实验正常启动
    registry2, _ = build_default_tool_registry(
        cfg=cfg,
        max_experiments=2,
        session_prefix="sess_idem",
        managed_runtime=runtime,
        session_id="sess_idem",
    )
    r4 = registry2.dispatch(
        "start_experiment",
        {"run_id": "exp_b", "lr": 1e-3, "epochs": 4, "idempotency_key": "k_exp_b"},
    )
    assert r4.ok is True
    assert r4.data is not None
    assert r4.data["reused"] is False
    assert r4.data["budget_used"] == 2
    assert _read_launch_count(cfg.experiments_dir / "exp_b") == 1


def test_recovery_scenario_a_crash_before_launch_a1(tmp_path: Path) -> None:
    """验证场景 A 刀口 A1（Write-Ahead 提交后、起进程前强杀）：重启后安全补启且总启动次数 = 1。"""
    cfg = _make_test_config(tmp_path)
    worker = _write_mock_train_worker(cfg.project_root)
    db = RuntimeDB(cfg.db_path)
    db.create_session(
        session_id="sess_a1",
        goal="测试 A1 启动前崩溃",
        system_prompt="sys",
        model_id="deepseek-flash",
        max_experiments=3,
        max_steps=10,
    )

    def _crash_at_a1(point: str, ctx: dict[str, Any]) -> None:
        del ctx
        if point == "after_write_ahead":
            raise _SimulatedCrashError("crash_before_spawn")

    old_runner = LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir)
    old_runtime = ManagedExperimentRuntime(
        db=db,
        runner=old_runner,
        project_root=cfg.project_root,
        experiments_dir=cfg.experiments_dir,
        poll_interval_sec=0.05,
        command_builder=_make_mock_command_builder(worker),
        command_hint="mock_train_worker.py",
        lifecycle_hook=_crash_at_a1,
    )

    # 1. 触发 A1 强杀：数据库已落盘 PENDING + PREPARING(pid=None)，但进程从未启动
    with pytest.raises(_SimulatedCrashError, match="crash_before_spawn"):
        old_runtime.submit_or_reuse_and_run(
            session_id="sess_a1",
            config={"lr": 1e-3, "epochs": 4, "checkpoint_every": 2, "resume": False},
            requested_run_id="exp_a1",
            run_id_generator=lambda: "exp_a1",
            max_experiments=3,
            tool_call_id="call_a1",
        )
    assert _read_launch_count(cfg.experiments_dir / "exp_a1") == 0

    # 2. 模拟全新进程重启恢复：识别从未启动，封存 att#1，创建 att#2 补启并成功
    new_runner = LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir)
    new_runtime = ManagedExperimentRuntime(
        db=db,
        runner=new_runner,
        project_root=cfg.project_root,
        experiments_dir=cfg.experiments_dir,
        poll_interval_sec=0.05,
        command_builder=_make_mock_command_builder(worker),
        command_hint="mock_train_worker.py",
    )
    report = RecoveryManager(db, new_runtime).recover_session("sess_a1", wait_if_running=True)

    assert report.jobs_reconciled == 1
    assert report.duplicate_launches == 0
    assert any(a.action == "retry_never_started" for a in report.actions)
    assert _read_launch_count(cfg.experiments_dir / "exp_a1") == 1

    job = db.get_job_by_idempotency_key("sess_a1", "tc:call_a1")
    assert job is not None
    assert job.status == JobStatus.SUCCEEDED
    attempts = db.list_job_attempts(job.job_id)
    assert len(attempts) == 2
    assert attempts[0].status == AttemptStatus.INTERRUPTED
    assert attempts[1].status == AttemptStatus.SUCCEEDED
    assert attempts[1].trigger_reason == AttemptTrigger.RECOVERY_NEVER_STARTED


def test_recovery_scenario_a_crash_after_spawn_before_pid_commit_a2_orphan_adoption(
    tmp_path: Path,
) -> None:
    """验证场景 A 刀口 A2（Popen 起完进程、写 PID 前强杀）：跨重启扫描认领孤儿，启动次数严格 = 1。"""
    cfg = _make_test_config(tmp_path)
    worker = _write_mock_train_worker(cfg.project_root)
    db = RuntimeDB(cfg.db_path)
    db.create_session(
        session_id="sess_a2",
        goal="测试 A2 孤儿认领",
        system_prompt="sys",
        model_id="deepseek-flash",
        max_experiments=3,
        max_steps=10,
    )

    spawned: dict[str, ProcessHandle] = {}

    def _crash_at_a2(point: str, ctx: dict[str, Any]) -> None:
        if point == "after_spawn_before_pid_commit":
            spawned["handle"] = ctx["handle"]
            raise _SimulatedCrashError("crash_before_pid_commit")

    old_runner = LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir)
    old_runtime = ManagedExperimentRuntime(
        db=db,
        runner=old_runner,
        project_root=cfg.project_root,
        experiments_dir=cfg.experiments_dir,
        poll_interval_sec=0.05,
        # 故意设较慢单轮耗时，确保重启扫描时真实孤儿进程仍在运行中
        command_builder=_make_mock_command_builder(worker, sleep_sec=0.35),
        command_hint="mock_train_worker.py",
        lifecycle_hook=_crash_at_a2,
    )

    try:
        with pytest.raises(_SimulatedCrashError, match="crash_before_pid_commit"):
            old_runtime.submit_or_reuse_and_run(
                session_id="sess_a2",
                config={"lr": 1e-3, "epochs": 4, "checkpoint_every": 2, "resume": False},
                requested_run_id="exp_a2",
                run_id_generator=lambda: "exp_a2",
                max_experiments=3,
                tool_call_id="call_a2",
            )

        # 1. 验证数据库里仍停留在 PREPARING 且 pid=None（模拟崩溃盲区）
        job_before = db.get_job_by_idempotency_key("sess_a2", "tc:call_a2")
        assert job_before is not None
        assert job_before.status == JobStatus.PENDING
        att_before = db.get_latest_attempt(job_before.job_id)
        assert att_before is not None
        assert att_before.status == AttemptStatus.PREPARING
        assert att_before.pid is None

        # 2. 全新 Runner + RecoveryManager 重启恢复：必须认领该活孤儿并等到成功，零重复启动！
        new_runner = LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir)
        new_runtime = ManagedExperimentRuntime(
            db=db,
            runner=new_runner,
            project_root=cfg.project_root,
            experiments_dir=cfg.experiments_dir,
            poll_interval_sec=0.05,
            command_builder=_make_mock_command_builder(worker, sleep_sec=0.35),
            command_hint="mock_train_worker.py",
        )
        report = RecoveryManager(db, new_runtime).recover_session("sess_a2", wait_if_running=True)

        assert report.jobs_reconciled == 1
        assert report.adopted_processes == 1
        assert report.duplicate_launches == 0
        assert any(a.action == "adopt_orphan_process" for a in report.actions)
        assert _read_launch_count(cfg.experiments_dir / "exp_a2") == 1

        job_after = db.get_job(job_before.job_id)
        assert job_after is not None
        assert job_after.status == JobStatus.SUCCEEDED
        assert job_after.attempt_count == 1
    finally:
        if "handle" in spawned:
            old_runner.terminate(spawned["handle"], grace_sec=2.0)


def test_recovery_scenario_a_crash_during_run_a3_and_before_finalize_a4(tmp_path: Path) -> None:
    """验证场景 A 刀口 A3（运行中强杀）与刀口 A4（落盘后写库前强杀）均零重复恢复。"""
    cfg = _make_test_config(tmp_path)
    worker = _write_mock_train_worker(cfg.project_root)
    db = RuntimeDB(cfg.db_path)
    db.create_session(
        session_id="sess_a34",
        goal="测试 A3 与 A4 崩溃恢复",
        system_prompt="sys",
        model_id="deepseek-flash",
        max_experiments=4,
        max_steps=10,
    )

    # --- 刀口 A3：PID 已写库 RUNNING，训练运行中途 Agent 崩溃 ---
    a3_handle: dict[str, ProcessHandle] = {}

    def _crash_at_a3(point: str, ctx: dict[str, Any]) -> None:
        if point == "after_pid_commit":
            a3_handle["handle"] = ctx["handle"]
            raise _SimulatedCrashError("crash_during_run")

    runner_a3 = LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir)
    rt_a3 = ManagedExperimentRuntime(
        db=db,
        runner=runner_a3,
        project_root=cfg.project_root,
        experiments_dir=cfg.experiments_dir,
        poll_interval_sec=0.05,
        command_builder=_make_mock_command_builder(worker, sleep_sec=0.25),
        command_hint="mock_train_worker.py",
        lifecycle_hook=_crash_at_a3,
    )
    try:
        with pytest.raises(_SimulatedCrashError, match="crash_during_run"):
            rt_a3.submit_or_reuse_and_run(
                session_id="sess_a34",
                config={"lr": 1e-3, "epochs": 4, "checkpoint_every": 2, "resume": False},
                requested_run_id="exp_a3",
                run_id_generator=lambda: "exp_a3",
                max_experiments=4,
                tool_call_id="call_a3",
            )

        restarted_runner = LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir)
        restarted_rt = ManagedExperimentRuntime(
            db=db,
            runner=restarted_runner,
            project_root=cfg.project_root,
            experiments_dir=cfg.experiments_dir,
            poll_interval_sec=0.05,
            command_builder=_make_mock_command_builder(worker, sleep_sec=0.25),
            command_hint="mock_train_worker.py",
        )
        rep_a3 = RecoveryManager(db, restarted_rt).recover_session("sess_a34", wait_if_running=True)
        assert rep_a3.adopted_processes == 1
        assert any(a.action == "adopt_running_process" for a in rep_a3.actions)
        assert _read_launch_count(cfg.experiments_dir / "exp_a3") == 1
    finally:
        if "handle" in a3_handle:
            runner_a3.terminate(a3_handle["handle"], grace_sec=2.0)

    # --- 刀口 A4：训练已结束落盘 metrics.json，但写库结算终态前 Agent 崩溃 ---
    def _crash_at_a4(point: str, ctx: dict[str, Any]) -> None:
        del ctx
        if point == "after_process_exit_before_finalize":
            raise _SimulatedCrashError("crash_before_finalize")

    rt_a4 = ManagedExperimentRuntime(
        db=db,
        runner=LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir),
        project_root=cfg.project_root,
        experiments_dir=cfg.experiments_dir,
        poll_interval_sec=0.05,
        command_builder=_make_mock_command_builder(worker, sleep_sec=0.02),
        command_hint="mock_train_worker.py",
        lifecycle_hook=_crash_at_a4,
    )
    with pytest.raises(_SimulatedCrashError, match="crash_before_finalize"):
        rt_a4.submit_or_reuse_and_run(
            session_id="sess_a34",
            config={"lr": 1e-3, "epochs": 4, "checkpoint_every": 2, "resume": False},
            requested_run_id="exp_a4",
            run_id_generator=lambda: "exp_a4",
            max_experiments=4,
            tool_call_id="call_a4",
        )

    clean_rt = ManagedExperimentRuntime(
        db=db,
        runner=LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir),
        project_root=cfg.project_root,
        experiments_dir=cfg.experiments_dir,
        poll_interval_sec=0.05,
        command_builder=_make_mock_command_builder(worker, sleep_sec=0.02),
        command_hint="mock_train_worker.py",
    )
    rep_a4 = RecoveryManager(db, clean_rt).recover_session("sess_a34", wait_if_running=True)
    assert rep_a4.jobs_reconciled == 1
    assert rep_a4.adopted_processes == 0
    assert any(a.action == "reconcile_from_metrics" for a in rep_a4.actions)
    assert _read_launch_count(cfg.experiments_dir / "exp_a4") == 1
    job_a4 = db.get_job_by_idempotency_key("sess_a34", "tc:call_a4")
    assert job_a4 is not None
    assert job_a4.status == JobStatus.SUCCEEDED


def test_recovery_scenario_b_checkpoint_resume_vs_divergence_and_no_ckpt_crash(
    tmp_path: Path,
) -> None:
    """验证场景 B：有 Checkpoint 时自动 --resume 续训成功（预算=1），梯度发散与无断点崩溃绝不误续训。"""
    cfg = _make_test_config(tmp_path)
    worker = _write_mock_train_worker(cfg.project_root)
    db = RuntimeDB(cfg.db_path)
    db.create_session(
        session_id="sess_b",
        goal="测试场景 B 断点续训与发散区分",
        system_prompt="sys",
        model_id="deepseek-flash",
        max_experiments=5,
        max_steps=10,
    )

    # 1. 训练子进程在第 2 轮存完 latest.pt 后强退（exit_code=1）-> Runtime 自动拉起尝试 #2 带 --resume 跑到第 6 轮
    rt_resume = ManagedExperimentRuntime(
        db=db,
        runner=LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir),
        project_root=cfg.project_root,
        experiments_dir=cfg.experiments_dir,
        poll_interval_sec=0.05,
        command_builder=_make_mock_command_builder(worker, sleep_sec=0.02, crash_first_at_epoch=2),
        command_hint="mock_train_worker.py",
    )
    res_ok = rt_resume.submit_or_reuse_and_run(
        session_id="sess_b",
        config={"lr": 1e-3, "epochs": 6, "checkpoint_every": 2, "resume": False},
        requested_run_id="exp_b_resume",
        run_id_generator=lambda: "exp_b_resume",
        max_experiments=5,
        tool_call_id="call_b1",
    )
    assert res_ok["ok"] is True
    assert res_ok["data"]["attempt_count"] == 2
    assert res_ok["data"]["resumed_from_epoch"] == 2
    assert res_ok["data"]["epochs_completed"] == 6
    assert res_ok["data"]["budget_used"] == 1  # 2 次物理尝试仍只占 1 次逻辑实验预算！

    job_b1 = db.get_job_by_idempotency_key("sess_b", "tc:call_b1")
    assert job_b1 is not None
    atts = db.list_job_attempts(job_b1.job_id)
    assert [a.status for a in atts] == [AttemptStatus.INTERRUPTED, AttemptStatus.SUCCEEDED]
    assert atts[1].is_resume is True
    assert atts[1].trigger_reason == AttemptTrigger.CHECKPOINT_RESUME
    assert atts[1].resumed_from_epoch == 2

    # 2. 梯度发散（exit_code=2, status=failed_diverged）：属于超参问题，绝不自动 --resume！
    rt_div = ManagedExperimentRuntime(
        db=db,
        runner=LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir),
        project_root=cfg.project_root,
        experiments_dir=cfg.experiments_dir,
        poll_interval_sec=0.05,
        command_builder=_make_mock_command_builder(worker, diverge=True),
        command_hint="mock_train_worker.py",
    )
    res_div = rt_div.submit_or_reuse_and_run(
        session_id="sess_b",
        config={"lr": 0.9, "epochs": 6, "checkpoint_every": 2, "resume": False},
        requested_run_id="exp_b_div",
        run_id_generator=lambda: "exp_b_div",
        max_experiments=5,
        tool_call_id="call_b2",
    )
    assert res_div["ok"] is True
    assert res_div["data"]["diverged"] is True
    assert res_div["data"]["attempt_count"] == 1
    job_div = db.get_job_by_idempotency_key("sess_b", "tc:call_b2")
    assert job_div is not None
    assert job_div.status == JobStatus.FAILED
    assert job_div.failure_kind == "diverged"

    # 3. 尚未存任何 Checkpoint 就异常退出 -> 直接标记 FAILED(process_crashed)，不空转重试
    rt_crash = ManagedExperimentRuntime(
        db=db,
        runner=LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir),
        project_root=cfg.project_root,
        experiments_dir=cfg.experiments_dir,
        poll_interval_sec=0.05,
        command_builder=_make_mock_command_builder(worker, crash_no_ckpt=True),
        command_hint="mock_train_worker.py",
    )
    res_crash = rt_crash.submit_or_reuse_and_run(
        session_id="sess_b",
        config={"lr": 1e-3, "epochs": 6, "checkpoint_every": 2, "resume": False},
        requested_run_id="exp_b_nockpt",
        run_id_generator=lambda: "exp_b_nockpt",
        max_experiments=5,
        tool_call_id="call_b3",
    )
    assert res_crash["ok"] is False
    assert res_crash["error_type"] == "runtime_error"
    assert res_crash["data"]["failure_kind"] == "process_crashed"
    assert res_crash["data"]["attempt_count"] == 1


def test_full_agent_loop_crash_and_resume_with_event_replay_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """端到端验收：AgentLoop 第 2 组实验运行中崩溃 -> 两阶段恢复 + Event Replay 无缝续跑 + CLI 核验。"""
    cfg = _make_test_config(tmp_path)
    worker = _write_mock_train_worker(cfg.project_root)
    db = RuntimeDB(cfg.db_path)
    session_id = "sess_e2e_crash"
    goal = "运行两组实验并输出最终报告"
    sys_prompt = "固定系统提示词_保持前缀缓存一致"
    db.create_session(
        session_id=session_id,
        goal=goal,
        system_prompt=sys_prompt,
        model_id="deepseek-flash",
        max_experiments=3,
        max_steps=10,
    )

    # 1. 第 1 阶段运行：Step 1 跑完 exp01；Step 2 刚拉起 exp02 写完 PID 后模拟 Agent 强杀！
    crash_state: dict[str, Any] = {"pid_commits": 0, "handle": None}

    def _crash_on_second_exp(point: str, ctx: dict[str, Any]) -> None:
        if point == "after_pid_commit":
            crash_state["pid_commits"] += 1
            if crash_state["pid_commits"] == 2:
                crash_state["handle"] = ctx["handle"]
                raise _SimulatedCrashError("agent_killed_mid_exp02")

    runner1 = LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir)
    rt1 = ManagedExperimentRuntime(
        db=db,
        runner=runner1,
        project_root=cfg.project_root,
        experiments_dir=cfg.experiments_dir,
        poll_interval_sec=0.05,
        command_builder=_make_mock_command_builder(worker, sleep_sec=0.15),
        command_hint="mock_train_worker.py",
        lifecycle_hook=_crash_on_second_exp,
    )
    reg1, tk1 = build_default_tool_registry(
        cfg=cfg,
        max_experiments=3,
        session_prefix=session_id,
        managed_runtime=rt1,
        session_id=session_id,
    )
    llm_before = _ScriptedLLMClient(
        [
            LLMResponse(
                content="先运行实验 1",
                tool_calls=[ToolCall(id="call_001", name="start_experiment", arguments_json='{"run_id": "e2e_exp01", "epochs": 4}')],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120, cache_hit_tokens=0),
                model="deepseek-flash",
            ),
            LLMResponse(
                content="再运行实验 2",
                tool_calls=[ToolCall(id="call_002", name="start_experiment", arguments_json='{"run_id": "e2e_exp02", "epochs": 4, "filter_ppg": true}')],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=200, completion_tokens=25, total_tokens=225, cache_hit_tokens=100),
                model="deepseek-flash",
            ),
        ]
    )
    loop1 = AgentLoop(
        llm_client=llm_before,
        registry=reg1,
        event_sink=SqliteEventSink(db, session_id),
        max_steps=10,
        max_experiments=3,
        system_prompt=sys_prompt,
    )

    try:
        with pytest.raises(_SimulatedCrashError, match="agent_killed_mid_exp02"):
            loop1.run(goal=goal, session_id=session_id, experiments_tracker=tk1.experiments_started)

        # 验证此时会话仍为 RUNNING（未终态）
        mid_sess = db.get_session(session_id)
        assert mid_sess is not None
        assert mid_sess.status == SessionStatus.RUNNING

        # 2. 模拟进程重启：全新 Runner + Runtime + RecoveryManager 执行两阶段恢复！
        runner2 = LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir)
        rt2 = ManagedExperimentRuntime(
            db=db,
            runner=runner2,
            project_root=cfg.project_root,
            experiments_dir=cfg.experiments_dir,
            poll_interval_sec=0.05,
            command_builder=_make_mock_command_builder(worker, sleep_sec=0.15),
            command_hint="mock_train_worker.py",
        )
        recovery = RecoveryManager(db, rt2)
        report = recovery.recover_session(session_id, wait_if_running=True)
        assert report.jobs_reconciled == 1
        assert report.duplicate_launches == 0

        resume_state = recovery.build_resume_state(session_id)
        assert resume_state.next_step == 3
        assert len(resume_state.pending_tool_calls) == 1
        assert resume_state.pending_tool_calls[0].id == "call_002"
        assert resume_state.pending_tool_calls[0].tool_call_logged is True

        # 3. 注入只含 Step 3 最终报告的 FakeLLM，验证绝不重调 Step 1/2 LLM 且 call_002 走幂等复用！
        llm_after = _ScriptedLLMClient(
            [
                LLMResponse(
                    content="恢复后汇总报告：e2e_exp01 与 e2e_exp02 均已零重复完成。",
                    tool_calls=[],
                    finish_reason="stop",
                    usage=TokenUsage(prompt_tokens=320, completion_tokens=40, total_tokens=360, cache_hit_tokens=260),
                    model="deepseek-flash",
                )
            ]
        )
        reg2, tk2 = build_default_tool_registry(
            cfg=cfg,
            max_experiments=3,
            session_prefix=session_id,
            managed_runtime=rt2,
            session_id=session_id,
        )
        loop2 = AgentLoop(
            llm_client=llm_after,
            registry=reg2,
            event_sink=SqliteEventSink(db, session_id),
            max_steps=10,
            max_experiments=3,
            system_prompt=sys_prompt,
        )
        summary = loop2.run(
            goal=goal,
            session_id=session_id,
            experiments_tracker=tk2.experiments_started,
            resume_state=resume_state,
        )

        # 4. 核心不变量断言：两实验均严格只启动 1 次、最终状态 COMPLETED、重启后 LLM 仅调用 1 次且前缀完整
        assert summary.status == "completed"
        assert summary.steps_used == 3
        assert summary.experiments_run == ["e2e_exp01", "e2e_exp02"]
        assert summary.total_prompt_tokens == 620
        assert summary.total_cache_hit_tokens == 360
        assert _read_launch_count(cfg.experiments_dir / "e2e_exp01") == 1
        assert _read_launch_count(cfg.experiments_dir / "e2e_exp02") == 1
        assert db.count_session_jobs(session_id) == 2

        assert len(llm_after.calls) == 1
        replayed_roles = [m["role"] for m in llm_after.calls[0]]
        assert replayed_roles == ["system", "user", "assistant", "tool", "assistant", "tool"]
        assert llm_after.calls[0][0]["content"] == sys_prompt
        assert llm_after.calls[0][-1]["tool_call_id"] == "call_002"
        assert '"reused": true' in llm_after.calls[0][-1]["content"]

        # 5. 校验 CLI status / export-trace / inspect-trace 直接基于 SQLite 正常运作
        monkeypatch.setattr("exp_agent.cli.load_config", lambda: cfg)
        assert cli_main(["status", "--session-id", session_id]) == 0
        status_out = capsys.readouterr().out
        assert "COMPLETED" in status_out
        assert "e2e_exp02" in status_out

        assert cli_main(["export-trace", "--session-id", session_id]) == 0
        export_out = capsys.readouterr().out
        assert "已从 SQLite 导出轨迹视图" in export_out
        assert (cfg.exports_dir / f"{session_id}.jsonl").exists()

        assert cli_main(["inspect-trace", "--session-id", session_id]) == 0
        trace_out = capsys.readouterr().out
        assert "SQLite(runtime.db)" in trace_out
        assert "幂等复用=1" in trace_out
    finally:
        if crash_state["handle"] is not None:
            runner1.terminate(crash_state["handle"], grace_sec=2.0)


def test_event_replay_handles_crash_right_after_final_answer_without_extra_llm_call(
    tmp_path: Path,
) -> None:
    """验证特殊边界：LLM 已返回最终报告但写 session_finished 前崩溃，恢复时 0 次额外 LLM 调用直接完结。"""
    cfg = _make_test_config(tmp_path)
    db = RuntimeDB(cfg.db_path)
    session_id = "sess_final_edge"
    db.create_session(
        session_id=session_id,
        goal="测试最终报告前崩溃边界",
        system_prompt="sys",
        model_id="deepseek-flash",
        max_experiments=2,
        max_steps=5,
    )
    sink = SqliteEventSink(db, session_id)
    sink.append("session_started", {"goal": "测试最终报告前崩溃边界"})
    sink.append(
        "llm_response",
        {
            "step": 1,
            "content": "最终报告已生成，无需再调工具。",
            "tool_calls": [],
            "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65, "cache_hit_tokens": 0},
        },
    )
    # 注意：故意不写 session_finished，模拟恰好死在写终态前

    rt = ManagedExperimentRuntime(
        db=db,
        runner=LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir),
        project_root=cfg.project_root,
        experiments_dir=cfg.experiments_dir,
    )
    recovery = RecoveryManager(db, rt)
    resume_state = recovery.build_resume_state(session_id)
    assert resume_state.terminal_final_answer == "最终报告已生成，无需再调工具。"
    assert resume_state.pending_tool_calls == []

    # 注入空剧本 LLM：只要多调 1 次就会抛 AssertionError
    zero_call_llm = _ScriptedLLMClient([])
    reg, _ = build_default_tool_registry(cfg=cfg, max_experiments=2, managed_runtime=rt, session_id=session_id)
    summary = AgentLoop(
        llm_client=zero_call_llm,
        registry=reg,
        event_sink=sink,
        max_steps=5,
        max_experiments=2,
        system_prompt="sys",
    ).run(goal="测试最终报告前崩溃边界", session_id=session_id, resume_state=resume_state)

    assert summary.status == "completed"
    assert summary.final_answer == "最终报告已生成，无需再调工具。"
    assert len(zero_call_llm.calls) == 0
    final_sess = db.get_session(session_id)
    assert final_sess is not None
    assert final_sess.status == SessionStatus.COMPLETED
