"""Research Experiment Agent 命令行控制入口（S3 Managed Runtime 默认 + V1 Legacy 兼容）。

提供五个子命令：
1. `run`           - 启动一次科研实验会话（默认走 S3 SQLite Managed Runtime，加 `--v1-legacy` 切回 V1）；
2. `resume`        - 对崩溃/中断的未终态会话执行两阶段恢复（Reconciliation 对账 + Event Replay 续跑）；
3. `status`        - 查看 SQLite 中全部会话或指定会话的作业/尝试实时状态与进程存活态；
4. `export-trace`  - 从 SQLite 单一事实源确定性导出 JSONL 轨迹视图；
5. `inspect-trace` - 复盘汇总会话轨迹（优先读 SQLite 权威事件表，兼容回退读 V1 JSONL 文件）。

用法：
    python -m exp_agent.cli run --goal "在最多 5 次实验预算内诊断并改进验证集 MAE"
    python -m exp_agent.cli resume --session-id s3_demo_01
    python -m exp_agent.cli status --session-id s3_demo_01
    python -m exp_agent.cli export-trace --session-id s3_demo_01
    python -m exp_agent.cli inspect-trace --session-id s3_demo_01
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from exp_agent.config import ProjectConfig, load_config
from exp_agent.harness.jsonl_log import JsonlEventLogger
from exp_agent.harness.llm_client import OpenAICompatibleLLMClient
from exp_agent.harness.loop import (
    AgentLoop,
    SessionSummary,
    build_default_system_prompt,
)
from exp_agent.harness.schemas import validate_safe_run_id
from exp_agent.harness.tools import build_default_tool_registry
from exp_agent.runtime.db import RuntimeDB, SqliteEventSink
from exp_agent.runtime.recovery import ManagedExperimentRuntime, RecoveryManager
from exp_agent.runtime.runner_local import LocalSubprocessRunner


def _configure_utf8_stdio() -> None:
    """在 Windows 终端尽量启用 UTF-8 输出，避免中文或特殊符号触发编码异常。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except OSError:
                pass


def _truncate_text(text: str, max_len: int = 140) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3] + "..."


def make_console_event_printer(quiet: bool = False) -> Callable[[str, dict[str, Any]], None]:
    """构造传给 `AgentLoop(on_event=...)` 的终端实时进度打印回调。"""

    def _printer(event_type: str, payload: dict[str, Any]) -> None:
        if quiet:
            return

        if event_type == "tool_call":
            step = payload.get("step")
            name = payload.get("name")
            raw_args = _truncate_text(str(payload.get("arguments_json", "{}")), 120)
            print(f"[Step {step:02d}] 调用工具 {name}({raw_args})", flush=True)
            return

        if event_type == "tool_result":
            step = payload.get("step")
            name = payload.get("name")
            elapsed = payload.get("elapsed_sec", 0.0)
            ok = bool(payload.get("ok"))
            res = payload.get("result") or {}

            if not ok:
                err_type = payload.get("error_type", "error")
                first_line = str(res.get("error", "")).splitlines()[0] if res.get("error") else ""
                print(
                    f"[Step {step:02d}] 工具失败 {name} ({elapsed:.2f}s) | "
                    f"{err_type}: {_truncate_text(first_line, 100)}",
                    flush=True,
                )
                return

            data = res.get("data") or {}
            detail = ""
            if name == "start_experiment":
                reused_tag = " [幂等复用]" if data.get("reused") else ""
                attempts_tag = (
                    f" attempts={data.get('attempt_count')}"
                    if data.get("attempt_count")
                    else ""
                )
                detail = (
                    f" | run_id={data.get('run_id')} status={data.get('status')} "
                    f"best_val_mae={data.get('best_val_mae')}{attempts_tag}{reused_tag} "
                    f"预算={data.get('budget_used')}/{data.get('budget_used', 0) + data.get('budget_remaining', 0)}"
                )
            elif name == "compare_experiments":
                detail = f" | count={data.get('count')} best_run_id={data.get('best_run_id')}"
            elif name == "inspect_subject_errors":
                subjects = data.get("subjects") or []
                worst = subjects[0] if subjects else None
                if worst:
                    detail = (
                        f" | 最差受试者={worst.get('subject_id')}({worst.get('record_id')}) "
                        f"mae={worst.get('mae')} bias={worst.get('bias')}"
                    )
            print(f"[Step {step:02d}] 工具完成 {name} ({elapsed:.2f}s){detail}", flush=True)
            return

        if event_type == "budget_guard":
            print(
                f"[Step {payload.get('step', 0):02d}] 触发护栏：{payload.get('reason')}",
                flush=True,
            )
            return

        if event_type == "session_error":
            print(
                f"[Step {payload.get('step', 0):02d}] 会话异常：{payload.get('error')}",
                flush=True,
            )

    return _printer


def print_session_summary(summary: SessionSummary) -> None:
    """以清晰结构打印会话汇总指标与最终分析报告。"""
    cache_rate = (
        (summary.total_cache_hit_tokens / summary.total_prompt_tokens) * 100.0
        if summary.total_prompt_tokens > 0
        else 0.0
    )
    print("\n" + "=" * 72)
    print(f"会话汇总 | session_id={summary.session_id} | status={summary.status}")
    print("=" * 72)
    print(f"  决策步数   : {summary.steps_used}")
    print(f"  工具调用数 : {summary.tool_calls_count}")
    print(f"  已跑实验   : {summary.experiments_run or '无'}")
    print(
        f"  Token 统计 : prompt={summary.total_prompt_tokens} "
        f"(cache_hit={summary.total_cache_hit_tokens}, {cache_rate:.1f}%) | "
        f"completion={summary.total_completion_tokens}"
    )
    print(f"  总耗时     : {summary.elapsed_sec:.2f}s")
    if summary.log_path:
        print(f"  轨迹日志   : {summary.log_path}")
    if summary.error_message:
        print(f"  错误信息   : {summary.error_message}")
    print("-" * 72)
    print("最终实验报告：")
    print(summary.final_answer or "(无最终文本输出)")
    print("=" * 72)


def _build_runtime_components(
    cfg: ProjectConfig,
    *,
    timeout_sec: int = 600,
    max_attempts: int = 3,
) -> tuple[RuntimeDB, LocalSubprocessRunner, ManagedExperimentRuntime, RecoveryManager]:
    """统一装配 S3 Managed Runtime 四件套（DB / L1 Runner / JobRuntime / RecoveryManager）。"""
    db = RuntimeDB(cfg.db_path)
    runner = LocalSubprocessRunner(
        project_root=cfg.project_root,
        allowed_runs_dir=cfg.experiments_dir,
    )
    runtime = ManagedExperimentRuntime(
        db=db,
        runner=runner,
        project_root=cfg.project_root,
        experiments_dir=cfg.experiments_dir,
        timeout_sec=timeout_sec,
        max_attempts=max_attempts,
    )
    recovery = RecoveryManager(db=db, runtime=runtime)
    return db, runner, runtime, recovery


def run_command(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    """执行 `run` 子命令：默认启动 S3 Managed Runtime 会话，可选 `--v1-legacy` 跑 V1 基线。"""
    # 1. 校验或自动生成安全 session_id，准备运行期目录
    cfg.ensure_runtime_dirs()
    prefix = "s2" if args.v1_legacy else "s3"
    session_id = (
        validate_safe_run_id(args.session_id)
        if args.session_id
        else f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    )
    max_experiments = (
        args.max_experiments
        if args.max_experiments is not None
        else cfg.max_experiments_per_session
    )
    max_steps = args.max_steps if args.max_steps is not None else cfg.max_agent_steps
    log_path = cfg.exports_dir / f"{session_id}.jsonl"
    llm_client = OpenAICompatibleLLMClient(cfg)

    # 2. V1 Legacy 分支（纯 JSONL + 同步阻塞，保留供 S5 V1 vs V2 评测对照）
    if args.v1_legacy:
        event_logger = JsonlEventLogger(log_path=log_path, session_id=session_id)
        registry, toolkit = build_default_tool_registry(
            cfg=cfg,
            max_experiments=max_experiments,
            session_prefix=session_id,
        )
        print(
            f"启动 V1 Legacy Agent 会话 | session_id={session_id} | model={cfg.llm_model_id} | "
            f"预算={max_experiments} 次实验 / {max_steps} 步"
        )
        print(f"任务目标：{args.goal}\n", flush=True)

        loop = AgentLoop(
            llm_client=llm_client,
            registry=registry,
            event_sink=event_logger,
            max_steps=max_steps,
            max_experiments=max_experiments,
            temperature=args.temperature,
            on_event=make_console_event_printer(quiet=args.quiet),
        )
        summary = loop.run(
            goal=args.goal,
            session_id=session_id,
            experiments_tracker=toolkit.experiments_started,
            log_path=log_path,
        )
        print_session_summary(summary)
        return 0 if summary.status == "completed" else 1

    # 3. S3 Managed Runtime 默认分支（SQLite 单一事实源 + Write-Ahead + L1 防护）
    db, _, runtime, _ = _build_runtime_components(
        cfg,
        timeout_sec=args.job_timeout,
        max_attempts=args.max_attempts,
    )
    if db.get_session(session_id) is not None:
        print(
            f"错误：会话 '{session_id}' 已存在于 {cfg.db_path}。"
            f"如需断点续跑请执行：python -m exp_agent.cli resume --session-id {session_id}"
        )
        return 1

    system_prompt = build_default_system_prompt(
        max_experiments=max_experiments,
        max_steps=max_steps,
    )
    db.create_session(
        session_id=session_id,
        goal=args.goal,
        system_prompt=system_prompt,
        model_id=cfg.llm_model_id,
        max_experiments=max_experiments,
        max_steps=max_steps,
        temperature=args.temperature,
        emit_started_event=False,
    )
    event_sink = SqliteEventSink(db=db, session_id=session_id)
    registry, toolkit = build_default_tool_registry(
        cfg=cfg,
        max_experiments=max_experiments,
        session_prefix=session_id,
        managed_runtime=runtime,
        session_id=session_id,
    )

    print(
        f"启动 S3 Managed Runtime 会话 | session_id={session_id} | model={cfg.llm_model_id} | "
        f"预算={max_experiments} 次实验 / {max_steps} 步 | db={cfg.db_path.name}"
    )
    print(f"任务目标：{args.goal}\n", flush=True)

    loop = AgentLoop(
        llm_client=llm_client,
        registry=registry,
        event_sink=event_sink,
        max_steps=max_steps,
        max_experiments=max_experiments,
        temperature=args.temperature,
        evidence_dir=cfg.experiments_dir,
        system_prompt=system_prompt,
        on_event=make_console_event_printer(quiet=args.quiet),
    )

    try:
        summary = loop.run(
            goal=args.goal,
            session_id=session_id,
            experiments_tracker=toolkit.experiments_started,
            log_path=log_path,
        )
    finally:
        # 无论正常完成还是中断退出，均从 SQLite 权威事件表导出最新 JSONL 轨迹视图
        if db.get_session(session_id) is not None:
            db.export_session_jsonl(session_id, log_path)

    print_session_summary(summary)
    return 0 if summary.status == "completed" else 1


def resume_command(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    """执行 `resume` 子命令：两阶段恢复未终态会话（先对账作业，再 Event Replay 续跑）。"""
    cfg.ensure_runtime_dirs()
    session_id = validate_safe_run_id(args.session_id)
    db, _, runtime, recovery = _build_runtime_components(
        cfg,
        timeout_sec=args.job_timeout,
        max_attempts=args.max_attempts,
    )

    # 1. 核验会话存在且未终态
    session = db.get_session(session_id)
    if session is None:
        print(f"错误：数据库 {cfg.db_path} 中未找到会话 '{session_id}'")
        return 1

    log_path = cfg.exports_dir / f"{session_id}.jsonl"
    if session.is_terminal:
        db.export_session_jsonl(session_id, log_path)
        print(
            f"提示：会话 '{session_id}' 已处于终态 {session.status.value}，无需恢复。"
            f"已刷新轨迹视图：{log_path}"
        )
        return 0 if session.status.value == "COMPLETED" else 1

    print(
        f"开始恢复会话 | session_id={session_id} | 当前步数={session.current_step}/{session.max_steps} | "
        f"数据库={cfg.db_path.name}",
        flush=True,
    )

    # 2. 阶段 1（Reconciliation）：核对全部未终态作业，收编活进程/结算产物/断点续训
    report = recovery.recover_session(session_id, wait_if_running=True)
    print(
        f"[恢复阶段 1 · 状态对账完成] 对账作业={report.jobs_reconciled} | "
        f"收编进程={report.adopted_processes} | 断点续训={report.resumed_attempts} | "
        f"重复启动={report.duplicate_launches}",
        flush=True,
    )
    for act in report.actions:
        print(f"  - [{act.action}] run_id={act.run_id}: {act.detail}", flush=True)

    # 3. 阶段 2（Event Replay）：重建上下文与挂起调用，装配 AgentLoop 无缝续跑
    resume_state = recovery.build_resume_state(session_id)
    print(
        f"[恢复阶段 2 · 事件重放完成] 重建消息={len(resume_state.messages)} 条 | "
        f"挂起工具调用={len(resume_state.pending_tool_calls)} | 续跑起始步={resume_state.next_step}\n",
        flush=True,
    )

    llm_client = OpenAICompatibleLLMClient(cfg)
    event_sink = SqliteEventSink(db=db, session_id=session_id)
    registry, toolkit = build_default_tool_registry(
        cfg=cfg,
        max_experiments=session.max_experiments,
        session_prefix=session_id,
        managed_runtime=runtime,
        session_id=session_id,
    )
    loop = AgentLoop(
        llm_client=llm_client,
        registry=registry,
        event_sink=event_sink,
        max_steps=session.max_steps,
        max_experiments=session.max_experiments,
        temperature=session.temperature,
        evidence_dir=cfg.experiments_dir,
        system_prompt=session.system_prompt,
        on_event=make_console_event_printer(quiet=args.quiet),
    )

    try:
        summary = loop.run(
            goal=session.goal,
            session_id=session_id,
            experiments_tracker=toolkit.experiments_started,
            log_path=log_path,
            resume_state=resume_state,
        )
    finally:
        db.export_session_jsonl(session_id, log_path)

    print_session_summary(summary)
    return 0 if summary.status == "completed" else 1


def status_command(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    """执行 `status` 子命令：查看 SQLite 中会话、逻辑作业与物理尝试的实时状态。"""
    if not cfg.db_path.exists():
        print(f"提示：尚未创建运行时数据库 {cfg.db_path}")
        return 0

    db, runner, _, _ = _build_runtime_components(cfg)

    # 1. 未指定 session_id：列出所有会话总览
    if not args.session_id:
        sessions = db.list_sessions()
        if not sessions:
            print("数据库中暂无会话记录。")
            return 0
        print(f"运行时数据库：{cfg.db_path}（共 {len(sessions)} 个会话）")
        print("-" * 78)
        for sess in sessions:
            job_cnt = db.count_session_jobs(sess.session_id)
            print(
                f"  {sess.session_id:<24} | status={sess.status.value:<18} | "
                f"step={sess.current_step:02d}/{sess.max_steps:02d} | "
                f"jobs={job_cnt}/{sess.max_experiments} | goal={_truncate_text(sess.goal, 40)}"
            )
        return 0

    # 2. 指定 session_id：展开打印该会话全部 Jobs 与 Attempts 及实时存活核验
    session_id = validate_safe_run_id(args.session_id)
    sess = db.get_session(session_id)
    if sess is None:
        print(f"错误：未找到会话 '{session_id}'")
        return 1

    jobs = db.list_session_jobs(session_id)
    events = db.get_session_events(session_id)
    print(f"会话详情 | session_id={sess.session_id} | status={sess.status.value}")
    print(
        f"  步数={sess.current_step}/{sess.max_steps} | 实验={len(jobs)}/{sess.max_experiments} | "
        f"事件数={len(events)} | prompt_tokens={sess.total_prompt_tokens}"
    )
    print(f"  目标={sess.goal}")
    print("-" * 78)

    if not jobs:
        print("  (暂无逻辑实验作业)")
        return 0

    for job in jobs:
        print(
            f"  [Job] {job.job_id} | run_id={job.run_id} | status={job.status.value} | "
            f"key={job.idempotency_key} | attempts={job.attempt_count}/{job.max_attempts}"
            + (f" | failure={job.failure_kind}" if job.failure_kind else "")
        )
        for att in db.list_job_attempts(job.job_id):
            alive_note = ""
            if att.pid is not None and att.process_create_time is not None:
                is_alive = runner.is_same_process(att.pid, att.process_create_time)
                alive_note = f" alive={is_alive}"
            print(
                f"     └─ Attempt #{att.attempt_no} ({att.attempt_id}) | "
                f"status={att.status.value} | trigger={att.trigger_reason.value} | "
                f"resume={att.is_resume} | pid={att.pid}{alive_note} | exit={att.exit_code}"
            )
    return 0


def export_trace_command(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    """执行 `export-trace` 子命令：从 SQLite 单一事实源确定性导出 JSONL 轨迹文件。"""
    session_id = validate_safe_run_id(args.session_id)
    if not cfg.db_path.exists():
        print(f"错误：运行时数据库不存在：{cfg.db_path}")
        return 1
    db = RuntimeDB(cfg.db_path)
    out_path = args.output.resolve() if args.output is not None else (cfg.exports_dir / f"{session_id}.jsonl")
    try:
        written = db.export_session_jsonl(session_id, out_path)
    except KeyError as exc:
        print(f"错误：{exc}")
        return 1
    count = len(db.get_session_events(session_id))
    print(f"已从 SQLite 导出轨迹视图：{written}（共 {count} 条事件）")
    return 0


def _summarize_events_and_print(source_label: str, events: list[dict[str, Any]]) -> int:
    """统一统计并打印事件轨迹（同时服务 SQLite 权威事件表与 V1 JSONL 文件）。"""
    if not events:
        print(f"轨迹为空：{source_label}")
        return 1

    tool_counts: Counter[str] = Counter()
    tool_failures = 0
    budget_guards = 0
    idempotent_reuses = 0
    recovery_actions = 0
    prompt_tokens = 0
    completion_tokens = 0
    cache_hit_tokens = 0
    finished_payload: dict[str, Any] | None = None
    started_payload: dict[str, Any] | None = None

    for ev in events:
        etype = ev.get("event_type")
        payload = ev.get("payload") or {}
        if etype == "session_started":
            started_payload = payload
        elif etype == "llm_response":
            usage = payload.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens", 0))
            completion_tokens += int(usage.get("completion_tokens", 0))
            cache_hit_tokens += int(usage.get("cache_hit_tokens", 0))
        elif etype == "tool_result":
            tool_counts[str(payload.get("name", "unknown"))] += 1
            if not payload.get("ok"):
                tool_failures += 1
        elif etype == "budget_guard":
            budget_guards += 1
        elif etype == "job_reused_idempotent":
            idempotent_reuses += 1
        elif etype == "recovery_action":
            recovery_actions += 1
        elif etype == "session_finished":
            finished_payload = payload

    cache_rate = (cache_hit_tokens / prompt_tokens) * 100.0 if prompt_tokens > 0 else 0.0

    print(f"轨迹复盘 | 来源={source_label}")
    print(f"  事件总数   : {len(events)} (seq 1..{events[-1].get('seq')})")
    if started_payload:
        print(f"  任务目标   : {started_payload.get('goal')}")
    if finished_payload:
        print(
            f"  最终状态   : {finished_payload.get('status')} | "
            f"步数={finished_payload.get('steps_used')} | "
            f"耗时={finished_payload.get('elapsed_sec')}s"
        )
        print(f"  已跑实验   : {finished_payload.get('experiments_run')}")
    else:
        print("  最终状态   : 未检测到 session_finished（会话可能异常中断）")
    print(
        f"  工具分布   : {dict(tool_counts)} | 工具失败={tool_failures} | 护栏触发={budget_guards}"
    )
    if idempotent_reuses or recovery_actions:
        print(f"  运行时恢复 : 恢复动作={recovery_actions} | 幂等复用={idempotent_reuses}")
    print(
        f"  Token 统计 : prompt={prompt_tokens} "
        f"(cache_hit={cache_hit_tokens}, {cache_rate:.1f}%) | "
        f"completion={completion_tokens}"
    )
    return 0


def inspect_trace_command(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    """执行 `inspect-trace` 子命令：优先从 SQLite 读取权威事件，兼容回退读 JSONL 文件。"""
    # 1. 若显式指定 --log-path，则直接回读目标 JSONL 文件（完全兼容 V1 评测脚本）
    if args.log_path is not None:
        log_path = args.log_path.resolve()
        if not log_path.exists():
            print(f"错误：未找到轨迹文件 {log_path}")
            return 1
        events = JsonlEventLogger(log_path=log_path, session_id=log_path.stem).read_events()
        return _summarize_events_and_print(str(log_path), events)

    # 2. 按 --session-id 查找：优先查 SQLite，再回退查 runs/exports/<session_id>.jsonl
    session_id = validate_safe_run_id(args.session_id)
    if cfg.db_path.exists():
        db = RuntimeDB(cfg.db_path)
        if db.get_session(session_id) is not None:
            db_events = [ev.to_jsonl_dict() for ev in db.get_session_events(session_id)]
            return _summarize_events_and_print(f"SQLite({cfg.db_path.name}):{session_id}", db_events)

    log_path = cfg.exports_dir / f"{session_id}.jsonl"
    if not log_path.exists():
        print(f"错误：SQLite 与 {log_path} 均未找到会话 '{session_id}' 的轨迹")
        return 1
    events = JsonlEventLogger(log_path=log_path, session_id=session_id).read_events()
    return _summarize_events_and_print(str(log_path), events)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m exp_agent.cli",
        description="Research Experiment Agent 命令行控制入口（S3 Managed Runtime）。",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 子命令 1：run
    run_parser = subparsers.add_parser("run", help="启动一次科研实验 Agent 会话。")
    run_parser.add_argument("--goal", required=True, help="实验任务目标描述。")
    run_parser.add_argument(
        "--session-id",
        default=None,
        help="可选会话编号（仅字母/数字/下划线/连字符）；省略时按 UTC 时间自动生成。",
    )
    run_parser.add_argument(
        "--max-experiments",
        type=int,
        default=None,
        help="覆盖本次会话最多允许启动的训练实验次数（默认读 .env 配置）。",
    )
    run_parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="覆盖最大 LLM 决策步数上限（默认读 .env 配置）。",
    )
    run_parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="LLM 采样温度，默认 0.0 以提升可复现性。",
    )
    run_parser.add_argument(
        "--job-timeout",
        type=int,
        default=600,
        help="单次训练子进程超时上限（秒），默认 600。",
    )
    run_parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="单次逻辑作业最多允许的物理尝试次数（含 --resume 断点续训），默认 3。",
    )
    run_parser.add_argument(
        "--v1-legacy",
        action="store_true",
        help="切换回 S2 V1 Legacy 模式（纯 JSONL + 同步阻塞，供 S5 消融对照）。",
    )
    run_parser.add_argument(
        "--quiet",
        action="store_true",
        help="关闭逐轮进度打印，仅输出最终汇总与报告。",
    )

    # 子命令 2：resume
    resume_parser = subparsers.add_parser(
        "resume",
        help="对崩溃/中断的未终态会话执行状态对账与断点续跑。",
    )
    resume_parser.add_argument("--session-id", required=True, help="待恢复的会话编号。")
    resume_parser.add_argument("--job-timeout", type=int, default=600, help="单次训练超时（秒）。")
    resume_parser.add_argument("--max-attempts", type=int, default=3, help="最大物理尝试次数。")
    resume_parser.add_argument("--quiet", action="store_true", help="关闭逐轮进度打印。")

    # 子命令 3：status
    status_parser = subparsers.add_parser("status", help="查看 SQLite 会话与实验作业实时状态。")
    status_parser.add_argument(
        "--session-id",
        default=None,
        help="可选会话编号；省略时列出全部会话总览。",
    )

    # 子命令 4：export-trace
    export_parser = subparsers.add_parser(
        "export-trace",
        help="从 SQLite 权威事件表确定性导出 JSONL 轨迹文件。",
    )
    export_parser.add_argument("--session-id", required=True, help="要导出的会话编号。")
    export_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="可选输出路径（默认导出至 runs/exports/<session_id>.jsonl）。",
    )

    # 子命令 5：inspect-trace
    trace_parser = subparsers.add_parser("inspect-trace", help="回读并汇总会话轨迹统计。")
    group = trace_parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--session-id", help="会话编号（优先读 SQLite，兼容回退读 JSONL）。")
    group.add_argument("--log-path", type=Path, help="直接指定 JSONL 轨迹文件路径。")
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config()

    if args.command == "run":
        return run_command(args, cfg)
    if args.command == "resume":
        return resume_command(args, cfg)
    if args.command == "status":
        return status_command(args, cfg)
    if args.command == "export-trace":
        return export_trace_command(args, cfg)
    if args.command == "inspect-trace":
        return inspect_trace_command(args, cfg)
    parser.error(f"未知子命令：{args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
