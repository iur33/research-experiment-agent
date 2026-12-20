"""Write-Ahead 托管作业执行器、状态对账核与重启恢复管理器（S3-C 核心）。

设计说明（对齐 ADR-003 / ADR-004 / ADR-005）：
- `ManagedExperimentRuntime` 统一承担“逻辑实验提交流程（Write-Ahead + 幂等四件套）”与
  “单作业物理对账核（Reconciliation）”，确保正常执行路径与崩溃恢复路径共用同一套确定性判定规则：
  1. 入口顺序铁律：先查 SQLite 幂等 -> 再查持久化预算 -> 再查防误覆盖 -> Write-Ahead 预写 -> 拉起进程；
  2. 场景 A（Agent 服务强杀）：覆盖 A1（启动前）、A2（写 PID 前孤儿认领）、A3（运行中收编）、
     A4（落盘后写库前结算）四大崩溃窗口，保障已提交实验重复启动次数严格为 0；
  3. 场景 B（训练子进程中断/强杀）：严格区分 `failed_diverged`（梯度发散，交回 LLM 调参）与
     外部意外中断（检测到 `checkpoints/latest.pt` 且未超 `max_attempts` 时自动创建下一 Attempt 携带 `--resume` 续训）。
- `RecoveryManager` 负责会话级两阶段重启恢复：
  阶段 1（Reconciliation）先对账全部未终态作业 -> 阶段 2（Event Replay）纯内存重放 `events`
  重建 `messages`、`pending_tool_calls` 与 Token/步数累加器，交回 `AgentLoop` 无缝续跑。
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from exp_agent.runtime.db import RuntimeDB
from exp_agent.runtime.models import (
    AttemptStatus,
    AttemptTrigger,
    JobAttemptRecord,
    JobRecord,
    JobStatus,
    PendingToolCall,
    RecoveryAction,
    RecoveryReport,
    SessionResumeState,
    compute_request_fingerprint,
    derive_idempotency_key,
)
from exp_agent.runtime.runner_base import (
    ExecutionRunner,
    ProcessHandle,
    ProcessStatus,
    RunCommandSpec,
)
from exp_agent.runtime.runner_local import read_log_tail

# 命令构造器与生命周期断点回调类型（供离线测试与 S5 故障注入精准触发 A1~A4 崩溃点）
CommandBuilder = Callable[[str, dict[str, Any], Path, bool], list[str]]
LifecycleHook = Callable[[str, dict[str, Any]], None]


def build_default_train_command(
    project_root: Path,
    python_executable: str,
    run_id: str,
    config: dict[str, Any],
    run_dir: Path,
    force_resume: bool = False,
) -> list[str]:
    """根据校验后的超参字典构造 `worker/train_ppg_hr.py` 标准命令行参数。"""
    script_path = project_root / "worker" / "train_ppg_hr.py"
    cmd = [
        python_executable,
        str(script_path),
        "--run-id",
        run_id,
        "--lr",
        str(config.get("lr", 1e-3)),
        "--epochs",
        str(config.get("epochs", 10)),
        "--batch-size",
        str(config.get("batch_size", 64)),
        "--hidden-channels",
        str(config.get("hidden_channels", 32)),
        "--dropout",
        str(config.get("dropout", 0.1)),
        "--weight-decay",
        str(config.get("weight_decay", 1e-4)),
        "--seed",
        str(config.get("seed", 42)),
        "--checkpoint-every",
        str(config.get("checkpoint_every", 5)),
        "--filter-ppg" if bool(config.get("filter_ppg", False)) else "--no-filter-ppg",
        "--output-dir",
        str(run_dir),
    ]
    if force_resume or bool(config.get("resume", False)):
        cmd.append("--resume")
    return cmd


def _parse_iso_timestamp(ts_utc: str | None) -> float | None:
    """将 ISO-8601 UTC 字符串转为 Unix 秒时间戳，用于孤儿进程扫描下界过滤。"""
    if not ts_utc:
        return None
    try:
        return datetime.fromisoformat(ts_utc).timestamp()
    except ValueError:
        return None


def _load_valid_metrics(
    run_dir: Path,
    *,
    expected_run_id: str,
    expected_target_epochs: int | None = None,
) -> dict[str, Any] | None:
    """读取并校验 `metrics.json` 是否属于当前作业的有效终态产物（防止误读前次续训旧指标）。"""
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return None
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("run_id") != expected_run_id:
        return None

    # 若本次是延长训练轮数的续训作业（如 10 -> 15 轮），排除磁盘上残留的旧 target_epochs=10 指标
    file_target = payload.get("target_epochs")
    if (
        expected_target_epochs is not None
        and file_target is not None
        and int(file_target) != int(expected_target_epochs)
    ):
        return None

    status = payload.get("status")
    if status not in ("succeeded", "failed_diverged"):
        return None
    return payload


def _read_checkpoint_epoch(checkpoint_path: Path) -> int | None:
    """尽力读取 `checkpoints/latest.pt` 中记录的已完成 epoch（兼容轻量测试 JSON 与真实 PyTorch 权重）。"""
    if not checkpoint_path.exists():
        return None
    try:
        raw_head = checkpoint_path.read_bytes()[:32].lstrip()
        if raw_head.startswith(b"{"):
            data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            epoch_val = data.get("epoch")
            return int(epoch_val) if epoch_val is not None else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        pass

    try:
        import torch

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and ckpt.get("epoch") is not None:
            return int(ckpt["epoch"])
    except Exception:  # noqa: BLE001 - 仅用于审计记录 epoch，读取失败不阻断 --resume 主流程
        return None
    return None


class ManagedExperimentRuntime:
    """融合 Write-Ahead 幂等提交、L1 进程托管与双类故障恢复对账的运行时执行核。"""

    def __init__(
        self,
        db: RuntimeDB,
        runner: ExecutionRunner,
        *,
        project_root: Path,
        experiments_dir: Path,
        python_executable: str | None = None,
        timeout_sec: int = 600,
        max_attempts: int = 3,
        poll_interval_sec: float = 0.2,
        command_builder: CommandBuilder | None = None,
        command_hint: str | None = "train_ppg_hr.py",
        lifecycle_hook: LifecycleHook | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts 必须大于等于 1")
        self.db = db
        self.runner = runner
        self.project_root = Path(project_root).resolve()
        self.experiments_dir = Path(experiments_dir).resolve()
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.python_executable = python_executable or sys.executable
        self.timeout_sec = int(timeout_sec)
        self.max_attempts = int(max_attempts)
        self.poll_interval_sec = float(poll_interval_sec)
        self.command_builder = command_builder
        self.command_hint = command_hint
        self.lifecycle_hook = lifecycle_hook

    def _emit_hook(self, point: str, context: dict[str, Any]) -> None:
        if self.lifecycle_hook is not None:
            self.lifecycle_hook(point, context)

    def _build_command(
        self,
        run_id: str,
        config: dict[str, Any],
        run_dir: Path,
        *,
        force_resume: bool = False,
    ) -> list[str]:
        if self.command_builder is not None:
            return self.command_builder(run_id, config, run_dir, force_resume)
        return build_default_train_command(
            project_root=self.project_root,
            python_executable=self.python_executable,
            run_id=run_id,
            config=config,
            run_dir=run_dir,
            force_resume=force_resume,
        )

    def _resolve_safe_run_dir(self, run_id: str) -> Path:
        base = self.experiments_dir.resolve()
        target = (base / run_id).resolve()
        if target.parent != base:
            raise ValueError(f"非法实验路径：{run_id}")
        return target

    def _build_tool_payload(
        self,
        job: JobRecord,
        *,
        max_experiments: int,
        reused: bool,
    ) -> dict[str, Any]:
        """根据终态 Job 与落盘 `metrics.json` 构造回传给 Agent 的统一结构化结果字典。"""
        run_dir = Path(job.run_dir)
        latest_att = self.db.get_latest_attempt(job.job_id)
        budget_used = self.db.count_session_jobs(job.session_id)
        budget_remaining = max(0, max_experiments - budget_used)
        target_epochs = job.config.get("epochs")
        metrics = _load_valid_metrics(
            run_dir,
            expected_run_id=job.run_id,
            expected_target_epochs=int(target_epochs) if target_epochs is not None else None,
        )

        # 1. 有合法 metrics.json（含正常完成或可预期的梯度发散 failed_diverged）
        if metrics is not None:
            diverged = bool(metrics.get("diverged", False))
            data: dict[str, Any] = {
                "job_id": job.job_id,
                "run_id": job.run_id,
                "status": str(metrics.get("status", "unknown")),
                "runtime_status": job.status.value,
                "exit_code": latest_att.exit_code if latest_att else None,
                "attempt_count": job.attempt_count,
                "reused": reused,
                "diverged": diverged,
                "divergence_reason": metrics.get("divergence_reason"),
                "split_evaluated": metrics.get("split_evaluated", "val"),
                "epochs_completed": metrics.get("epochs_completed"),
                "target_epochs": metrics.get("target_epochs"),
                "resumed_from_epoch": metrics.get("resumed_from_epoch"),
                "best_epoch": metrics.get("best_epoch"),
                "best_val_mae": metrics.get("best_val_mae"),
                "best_val_rmse": metrics.get("best_val_rmse"),
                "final_val_mae": metrics.get("final_val_mae"),
                "elapsed_sec": metrics.get("elapsed_sec"),
                "idempotency_key": job.idempotency_key,
                "budget_used": budget_used,
                "budget_remaining": budget_remaining,
            }
            if diverged:
                data["hint"] = "本次训练发生梯度发散，建议先调用 inspect_logs 查看日志再调低 lr。"
            return {"ok": True, "data": data}

        # 2. 无有效 metrics.json（基础设施崩溃/超时/超最大续训次数）
        stderr_tail = ""
        if latest_att and latest_att.stderr_log_path:
            stderr_tail = read_log_tail(Path(latest_att.stderr_log_path), max_lines=20)
        error_msg = job.error_message or (
            f"训练作业异常结束（status={job.status.value}, failure_kind={job.failure_kind}），"
            f"且未产出 metrics.json。stderr 尾部：{stderr_tail or '(空)'}"
        )
        return {
            "ok": False,
            "error_type": "runtime_error",
            "error": error_msg,
            "data": {
                "job_id": job.job_id,
                "run_id": job.run_id,
                "runtime_status": job.status.value,
                "failure_kind": job.failure_kind,
                "attempt_count": job.attempt_count,
                "reused": reused,
                "exit_code": latest_att.exit_code if latest_att else None,
                "idempotency_key": job.idempotency_key,
                "budget_used": budget_used,
                "budget_remaining": budget_remaining,
            },
        }

    def _handle_existing_idempotent_job(
        self,
        existing: JobRecord,
        *,
        request_fingerprint: str,
        max_experiments: int,
    ) -> dict[str, Any]:
        """处理命中 `(session_id, idempotency_key)` 的重复提交：验指纹 -> 复用或合并等待。"""
        # 1. 指纹不一致：拦截“同键异参”串账风险
        if existing.request_fingerprint != request_fingerprint:
            return {
                "ok": False,
                "error_type": "idempotency_conflict",
                "error": (
                    f"幂等键 '{existing.idempotency_key}' 已绑定到历史作业 "
                    f"'{existing.job_id}'（run_id={existing.run_id}）的不同超参配置。"
                    "若要开展新实验，请更换新的 idempotency_key。"
                ),
            }

        # 2. 指纹一致：若尚未终态先执行统一对账并等待完成，绝不另起新进程
        final_job = existing
        if not final_job.is_terminal:
            final_job, _ = self.reconcile_job(final_job.job_id, wait_if_running=True)

        # 3. 写入幂等复用审计事件并直接返回历史结果（0 新启动、0 重复扣预算）
        self.db.record_event(
            session_id=final_job.session_id,
            event_type="job_reused_idempotent",
            job_id=final_job.job_id,
            attempt_id=final_job.latest_attempt_id,
            payload={
                "job_id": final_job.job_id,
                "run_id": final_job.run_id,
                "idempotency_key": final_job.idempotency_key,
                "status": final_job.status.value,
                "attempt_count": final_job.attempt_count,
            },
        )
        return self._build_tool_payload(
            final_job,
            max_experiments=max_experiments,
            reused=True,
        )

    def submit_or_reuse_and_run(
        self,
        *,
        session_id: str,
        config: dict[str, Any],
        requested_run_id: str | None,
        run_id_generator: Callable[[], str],
        max_experiments: int,
        tool_call_id: str | None = None,
        explicit_idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """按“先查幂等 -> 查持久预算 -> 查防覆盖 -> Write-Ahead 预写 -> 托管执行”推进单次实验。"""
        # 1. 派生确定性幂等键与超参指纹
        idempotency_key = derive_idempotency_key(
            explicit_key=explicit_idempotency_key,
            tool_call_id=tool_call_id,
        )
        fingerprint = compute_request_fingerprint(config)

        # 2. 顺序铁律第 1 步：最先按 (session_id, idempotency_key) 查重（排在预算和防覆盖之前！）
        existing = self.db.get_job_by_idempotency_key(session_id, idempotency_key)
        if existing is not None:
            return self._handle_existing_idempotent_job(
                existing,
                request_fingerprint=fingerprint,
                max_experiments=max_experiments,
            )

        # 3. 顺序铁律第 2 步：以 SQLite `jobs` 表为持久化预算唯一事实源执行守门
        budget_used = self.db.count_session_jobs(session_id)
        if budget_used >= max_experiments:
            started_runs = [j.run_id for j in self.db.list_session_jobs(session_id)]
            return {
                "ok": False,
                "error_type": "budget_exceeded",
                "error": (
                    f"已达到本会话最大实验次数上限（{max_experiments} 次）。"
                    f"已运行实验：{started_runs}。"
                    "请不要再启动新实验，改为汇总对比现有实验并输出最终报告。"
                ),
            }

        # 4. 顺序铁律第 3 步：解析唯一 run_id 并校验续训前提 / 防覆盖红线
        is_resume_job = bool(config.get("resume", False))
        if requested_run_id is not None:
            run_id = requested_run_id
        else:
            # 自动生成同时避开磁盘已有目录与数据库已有作业的编号
            while True:
                candidate = run_id_generator()
                if (
                    not (self.experiments_dir / candidate).exists()
                    and self.db.get_latest_job_by_run_id(candidate) is None
                ):
                    run_id = candidate
                    break

        run_dir = self._resolve_safe_run_dir(run_id)
        latest_ckpt = run_dir / "checkpoints" / "latest.pt"

        if is_resume_job:
            if not latest_ckpt.exists():
                return {
                    "ok": False,
                    "error_type": "not_found",
                    "error": f"无法断点续训 '{run_id}'：未找到 {latest_ckpt.name}",
                }
        elif (run_dir / "config.json").exists():
            return {
                "ok": False,
                "error_type": "already_exists",
                "error": (
                    f"实验 '{run_id}' 已存在历史产物。为防误覆盖，请更换新的 run_id，"
                    "或显式传入 resume=true 从断点续训。"
                ),
            }

        # 5. 顺序铁律第 4 步：Write-Ahead 预写事务（先落库 PENDING/PREPARING，再允许拉起子进程！）
        stdout_log = run_dir / "runner_stdout.log"
        stderr_log = run_dir / "runner_stderr.log"
        command = self._build_command(run_id, config, run_dir, force_resume=is_resume_job)

        try:
            job, attempt = self.db.create_job_and_preparing_attempt(
                session_id=session_id,
                run_id=run_id,
                idempotency_key=idempotency_key,
                request_fingerprint=fingerprint,
                config=config,
                run_dir=run_dir,
                command=command,
                stdout_log_path=stdout_log,
                stderr_log_path=stderr_log,
                tool_call_id=tool_call_id,
                is_resume_job=is_resume_job,
                resumed_from_checkpoint=str(latest_ckpt) if is_resume_job else None,
                max_attempts=self.max_attempts,
                runner_type=self.runner.runner_type,
            )
        except sqlite3.IntegrityError:
            # 并发 TOCTOU 兜底：若同时刻另一请求抢先写入了相同幂等键，直接转入幂等复用路径
            raced = self.db.get_job_by_idempotency_key(session_id, idempotency_key)
            if raced is None:
                raise
            return self._handle_existing_idempotent_job(
                raced,
                request_fingerprint=fingerprint,
                max_experiments=max_experiments,
            )

        self._emit_hook(
            "after_write_ahead",
            {"job_id": job.job_id, "attempt_id": attempt.attempt_id, "run_id": run_id},
        )

        # 6. 拉起进程、回填 PID+创建时间、托管等待并在需要时自动执行场景 B 断点续训
        final_job, _ = self._launch_and_drive_loop(job, attempt)
        return self._build_tool_payload(
            final_job,
            max_experiments=max_experiments,
            reused=False,
        )

    def _launch_and_drive_loop(
        self,
        job: JobRecord,
        attempt: JobAttemptRecord,
    ) -> tuple[JobRecord, list[RecoveryAction]]:
        """驱动一次或多次（--resume 续训）物理尝试直至该逻辑作业进入终态。"""
        actions: list[RecoveryAction] = []
        current_job = job
        current_attempt = attempt

        while True:
            run_dir = Path(current_job.run_dir)
            stdout_log = Path(current_attempt.stdout_log_path or (run_dir / "runner_stdout.log"))
            stderr_log = Path(current_attempt.stderr_log_path or (run_dir / "runner_stderr.log"))

            # 1. 通过 ExecutionRunner 非阻塞拉起子进程（脱敏、文件重定向、新进程组）
            spec = RunCommandSpec(
                command=list(current_attempt.command),
                cwd=self.project_root,
                run_dir=run_dir,
                stdout_log_path=stdout_log,
                stderr_log_path=stderr_log,
                timeout_sec=self.timeout_sec,
            )
            handle = self.runner.start(spec)
            self._emit_hook(
                "after_spawn_before_pid_commit",
                {
                    "job_id": current_job.job_id,
                    "attempt_id": current_attempt.attempt_id,
                    "handle": handle,
                },
            )

            # 2. 立即把 (pid, process_create_time) 原子写回 SQLite，推进到 RUNNING
            current_job, current_attempt = self.db.mark_attempt_running(
                current_attempt.attempt_id,
                pid=handle.pid,
                process_create_time=handle.process_create_time,
                started_at_utc=handle.started_at_utc,
                adopted=False,
            )
            self._emit_hook(
                "after_pid_commit",
                {
                    "job_id": current_job.job_id,
                    "attempt_id": current_attempt.attempt_id,
                    "handle": handle,
                },
            )

            # 3. 托管等待子进程退出（或超时强杀进程树）并执行退出后结算
            proc_status = self.runner.wait(
                handle,
                timeout_sec=self.timeout_sec,
                poll_interval_sec=self.poll_interval_sec,
            )
            self._emit_hook(
                "after_process_exit_before_finalize",
                {
                    "job_id": current_job.job_id,
                    "attempt_id": current_attempt.attempt_id,
                    "proc_status": proc_status,
                },
            )

            settled_job, next_attempt, step_actions = self._settle_exited_attempt(
                current_job,
                current_attempt,
                proc_status,
            )
            actions.extend(step_actions)
            if next_attempt is None:
                return settled_job, actions

            # 4. 命中场景 B（有 Checkpoint 且未超上限）：进入下一轮 --resume 物理尝试
            current_job = settled_job
            current_attempt = next_attempt

    def _settle_exited_attempt(
        self,
        job: JobRecord,
        attempt: JobAttemptRecord,
        proc_status: ProcessStatus,
    ) -> tuple[JobRecord, JobAttemptRecord | None, list[RecoveryAction]]:
        """对已退出（或超时）的物理尝试执行四分支结算；若需断点续训则返回下一 Attempt。"""
        run_dir = Path(job.run_dir)
        latest_ckpt = run_dir / "checkpoints" / "latest.pt"
        ckpt_str = str(latest_ckpt) if latest_ckpt.exists() else None
        target_epochs = job.config.get("epochs")
        metrics = _load_valid_metrics(
            run_dir,
            expected_run_id=job.run_id,
            expected_target_epochs=int(target_epochs) if target_epochs is not None else None,
        )

        # 分支 1：超时被强杀 -> 标记 TIMED_OUT 并终止作业（防止超时无限循环重跑）
        if proc_status.timed_out:
            final_job = self.db.finalize_job(
                job.job_id,
                job_status=JobStatus.FAILED,
                attempt_id=attempt.attempt_id,
                attempt_status=AttemptStatus.TIMED_OUT,
                exit_code=-1,
                latest_checkpoint_path=ckpt_str,
                failure_kind="timeout",
                error_message=f"训练子进程超过 {self.timeout_sec} 秒超时限制，已安全终止进程树",
            )
            action = RecoveryAction(
                job_id=job.job_id,
                run_id=job.run_id,
                action="mark_timed_out",
                detail=f"尝试 #{attempt.attempt_no} 超时终止",
                attempt_id=attempt.attempt_id,
                previous_status=job.status.value,
                new_status=final_job.status.value,
            )
            return final_job, None, [action]

        # 分支 2：磁盘已有合法 metrics.json（正常成功 或 可预期的梯度发散 failed_diverged）
        if metrics is not None:
            metrics_path = str(run_dir / "metrics.json")
            if metrics.get("status") == "succeeded":
                final_job = self.db.finalize_job(
                    job.job_id,
                    job_status=JobStatus.SUCCEEDED,
                    attempt_id=attempt.attempt_id,
                    attempt_status=AttemptStatus.SUCCEEDED,
                    exit_code=proc_status.exit_code if proc_status.exit_code is not None else 0,
                    metrics_path=metrics_path,
                    latest_checkpoint_path=ckpt_str,
                    extra_payload={
                        "best_val_mae": metrics.get("best_val_mae"),
                        "epochs_completed": metrics.get("epochs_completed"),
                    },
                )
                action = RecoveryAction(
                    job_id=job.job_id,
                    run_id=job.run_id,
                    action="reconcile_from_metrics",
                    detail=f"基于 metrics.json 结算成功（best_val_mae={metrics.get('best_val_mae')}）",
                    attempt_id=attempt.attempt_id,
                    previous_status=job.status.value,
                    new_status=final_job.status.value,
                )
                return final_job, None, [action]

            # 梯度发散（exit_code=2, status="failed_diverged"）：属于超参问题，绝不自动 --resume！
            reason = str(metrics.get("divergence_reason") or "训练出现 NaN/Inf 梯度发散")
            final_job = self.db.finalize_job(
                job.job_id,
                job_status=JobStatus.FAILED,
                attempt_id=attempt.attempt_id,
                attempt_status=AttemptStatus.FAILED,
                exit_code=proc_status.exit_code if proc_status.exit_code is not None else 2,
                metrics_path=metrics_path,
                latest_checkpoint_path=ckpt_str,
                failure_kind="diverged",
                error_message=reason,
            )
            action = RecoveryAction(
                job_id=job.job_id,
                run_id=job.run_id,
                action="reconcile_diverged",
                detail=f"检测到梯度发散（不自动续训，交由 LLM 诊断调参）：{reason}",
                attempt_id=attempt.attempt_id,
                previous_status=job.status.value,
                new_status=final_job.status.value,
            )
            return final_job, None, [action]

        # 分支 3：无 metrics.json 但存在 checkpoints/latest.pt -> 触发场景 B 自动断点续训！
        if latest_ckpt.exists():
            resumed_epoch = _read_checkpoint_epoch(latest_ckpt)
            if not attempt.is_terminal:
                self.db.mark_attempt_ended(
                    attempt.attempt_id,
                    status=AttemptStatus.INTERRUPTED,
                    exit_code=proc_status.exit_code,
                    error_message=(
                        f"训练子进程中途异常退出（exit_code={proc_status.exit_code}），"
                        f"已保留断点 {latest_ckpt.name}（epoch={resumed_epoch}）"
                    ),
                    checkpoint_path=ckpt_str,
                )

            refreshed_job = self.db.get_job(job.job_id) or job
            if refreshed_job.attempt_count < refreshed_job.max_attempts:
                resume_cmd = self._build_command(
                    refreshed_job.run_id,
                    refreshed_job.config,
                    run_dir,
                    force_resume=True,
                )
                next_job, next_att = self.db.create_next_attempt(
                    refreshed_job.job_id,
                    trigger_reason=AttemptTrigger.CHECKPOINT_RESUME,
                    is_resume=True,
                    command=resume_cmd,
                    stdout_log_path=run_dir / "runner_stdout.log",
                    stderr_log_path=run_dir / "runner_stderr.log",
                    resumed_from_checkpoint=ckpt_str,
                    resumed_from_epoch=resumed_epoch,
                    runner_type=self.runner.runner_type,
                )
                action = RecoveryAction(
                    job_id=next_job.job_id,
                    run_id=next_job.run_id,
                    action="resume_from_checkpoint",
                    detail=(
                        f"尝试 #{attempt.attempt_no} 中断后检测到 latest.pt（epoch={resumed_epoch}），"
                        f"已创建尝试 #{next_att.attempt_no} 携带 --resume 续训"
                    ),
                    attempt_id=next_att.attempt_id,
                    previous_status=AttemptStatus.INTERRUPTED.value,
                    new_status=AttemptStatus.PREPARING.value,
                )
                return next_job, next_att, [action]

            # 已达最大尝试次数上限：停止重试防止死循环
            final_job = self.db.finalize_job(
                refreshed_job.job_id,
                job_status=JobStatus.FAILED,
                latest_checkpoint_path=ckpt_str,
                failure_kind="max_attempts_exceeded",
                error_message=(
                    f"训练多次异常中断并已达到最大尝试次数上限（{refreshed_job.max_attempts} 次），停止自动续训"
                ),
            )
            action = RecoveryAction(
                job_id=final_job.job_id,
                run_id=final_job.run_id,
                action="mark_max_attempts_exceeded",
                detail=f"超过最大续训尝试次数（{refreshed_job.max_attempts}）",
                attempt_id=attempt.attempt_id,
                previous_status=refreshed_job.status.value,
                new_status=final_job.status.value,
            )
            return final_job, None, [action]

        # 分支 4：既无 metrics.json 也无 checkpoints/latest.pt -> 标记失败交还 LLM
        stderr_tail = (
            read_log_tail(Path(attempt.stderr_log_path), max_lines=15)
            if attempt.stderr_log_path
            else ""
        )
        err_msg = (
            f"训练进程异常退出（exit_code={proc_status.exit_code}），"
            f"无 metrics.json 且无可用 Checkpoint（latest.pt 不存在）。"
            f"stderr 尾部：{stderr_tail or '(空)'}"
        )
        final_job = self.db.finalize_job(
            job.job_id,
            job_status=JobStatus.FAILED,
            attempt_id=attempt.attempt_id,
            attempt_status=AttemptStatus.FAILED,
            exit_code=proc_status.exit_code,
            failure_kind="process_crashed",
            error_message=err_msg,
        )
        action = RecoveryAction(
            job_id=final_job.job_id,
            run_id=final_job.run_id,
            action="mark_failed_no_checkpoint",
            detail=err_msg,
            attempt_id=attempt.attempt_id,
            previous_status=job.status.value,
            new_status=final_job.status.value,
        )
        return final_job, None, [action]

    def reconcile_job(
        self,
        job_id: str,
        *,
        wait_if_running: bool = True,
    ) -> tuple[JobRecord, list[RecoveryAction]]:
        """对单个未终态作业执行物理对账（覆盖 A1/A2/A3/A4 与场景 B，确保零重复启动）。"""
        job = self.db.get_job(job_id)
        if job is None:
            raise KeyError(f"逻辑作业 '{job_id}' 不存在")
        if job.is_terminal:
            return job, []

        actions: list[RecoveryAction] = []
        latest_att = self.db.get_latest_attempt(job_id)
        run_dir = Path(job.run_dir)
        target_epochs = job.config.get("epochs")

        # 情况 1：最新尝试处于 PREPARING（刀口 A1 启动前崩 / 刀口 A2 起完进程写 PID 前崩）
        if latest_att is not None and latest_att.status == AttemptStatus.PREPARING:
            created_ts = _parse_iso_timestamp(latest_att.created_at_utc)
            orphan = self.runner.find_orphaned_process(
                run_dir,
                command_hint=self.command_hint,
                created_after_ts=created_ts,
            )

            # 1a. 刀口 A2（孤儿活进程存在）：回填 PID+创建时间直接收编，绝不重复拉起！
            if orphan is not None:
                job, latest_att = self.db.mark_attempt_running(
                    latest_att.attempt_id,
                    pid=orphan.pid,
                    process_create_time=orphan.process_create_time,
                    started_at_utc=orphan.started_at_utc,
                    adopted=True,
                )
                actions.append(
                    RecoveryAction(
                        job_id=job.job_id,
                        run_id=job.run_id,
                        action="adopt_orphan_process",
                        detail=f"刀口 A2 认领活着的孤儿训练进程 PID={orphan.pid}（0 重复启动）",
                        attempt_id=latest_att.attempt_id,
                        previous_status=AttemptStatus.PREPARING.value,
                        new_status=AttemptStatus.RUNNING.value,
                    )
                )
                if not wait_if_running:
                    return job, actions
                proc_status = self.runner.wait(
                    orphan,
                    timeout_sec=self.timeout_sec,
                    poll_interval_sec=self.poll_interval_sec,
                )
                settled_job, next_att, sub_actions = self._settle_exited_attempt(
                    job, latest_att, proc_status
                )
                actions.extend(sub_actions)
                if next_att is not None:
                    settled_job, loop_actions = self._launch_and_drive_loop(settled_job, next_att)
                    actions.extend(loop_actions)
                return settled_job, actions

            # 1b. 刀口 A2（孤儿已跑完并落盘 metrics.json 或存了 Checkpoint）：复用统一结算核
            metrics = _load_valid_metrics(
                run_dir,
                expected_run_id=job.run_id,
                expected_target_epochs=int(target_epochs) if target_epochs is not None else None,
            )
            latest_ckpt = run_dir / "checkpoints" / "latest.pt"
            if metrics is not None or latest_ckpt.exists():
                settled_job, next_att, sub_actions = self._settle_exited_attempt(
                    job,
                    latest_att,
                    ProcessStatus(alive=False, exit_code=None, status_label="not_found"),
                )
                actions.extend(sub_actions)
                if next_att is not None and wait_if_running:
                    settled_job, loop_actions = self._launch_and_drive_loop(settled_job, next_att)
                    actions.extend(loop_actions)
                return settled_job, actions

            # 1c. 纯刀口 A1（写库后、起进程前强杀，无活进程且无任何产物）：安全补启动
            self.db.mark_attempt_ended(
                latest_att.attempt_id,
                status=AttemptStatus.INTERRUPTED,
                exit_code=None,
                error_message="Agent 在启动训练子进程前中断（PREPARING 未启动）",
            )
            refreshed = self.db.get_job(job.job_id) or job
            if refreshed.attempt_count < refreshed.max_attempts:
                cmd = self._build_command(
                    refreshed.run_id,
                    refreshed.config,
                    run_dir,
                    force_resume=refreshed.is_resume_job,
                )
                next_job, next_att = self.db.create_next_attempt(
                    refreshed.job_id,
                    trigger_reason=AttemptTrigger.RECOVERY_NEVER_STARTED,
                    is_resume=refreshed.is_resume_job,
                    command=cmd,
                    stdout_log_path=run_dir / "runner_stdout.log",
                    stderr_log_path=run_dir / "runner_stderr.log",
                    resumed_from_checkpoint=refreshed.latest_checkpoint_path,
                    runner_type=self.runner.runner_type,
                )
                actions.append(
                    RecoveryAction(
                        job_id=next_job.job_id,
                        run_id=next_job.run_id,
                        action="retry_never_started",
                        detail=f"刀口 A1 确认尝试 #{latest_att.attempt_no} 从未启动，创建尝试 #{next_att.attempt_no} 补启",
                        attempt_id=next_att.attempt_id,
                        previous_status=AttemptStatus.PREPARING.value,
                        new_status=AttemptStatus.PREPARING.value,
                    )
                )
                if not wait_if_running:
                    return next_job, actions
                final_job, loop_actions = self._launch_and_drive_loop(next_job, next_att)
                actions.extend(loop_actions)
                return final_job, actions

            final_job = self.db.finalize_job(
                refreshed.job_id,
                job_status=JobStatus.FAILED,
                failure_kind="max_attempts_exceeded",
                error_message=f"启动前多次中断并超过最大尝试次数（{refreshed.max_attempts}）",
            )
            return final_job, actions

        # 情况 2：最新尝试处于 RUNNING（刀口 A3 运行中强杀 / 刀口 A4 落盘后写库前强杀）
        if latest_att is not None and latest_att.status == AttemptStatus.RUNNING:
            if latest_att.pid is not None and latest_att.process_create_time is not None:
                handle = ProcessHandle(
                    pid=latest_att.pid,
                    process_create_time=latest_att.process_create_time,
                    command=list(latest_att.command),
                    run_dir=run_dir,
                    stdout_log_path=Path(
                        latest_att.stdout_log_path or (run_dir / "runner_stdout.log")
                    ),
                    stderr_log_path=Path(
                        latest_att.stderr_log_path or (run_dir / "runner_stderr.log")
                    ),
                    started_at_utc=latest_att.started_at_utc or latest_att.created_at_utc,
                    runner_type=latest_att.runner_type,
                )
                proc_status = self.runner.inspect(handle)
                if proc_status.alive:
                    actions.append(
                        RecoveryAction(
                            job_id=job.job_id,
                            run_id=job.run_id,
                            action="adopt_running_process",
                            detail=f"核验指纹匹配，原训练进程 PID={handle.pid} 仍在运行，直接收编等待（0 重复启动）",
                            attempt_id=latest_att.attempt_id,
                            previous_status=job.status.value,
                            new_status=job.status.value,
                        )
                    )
                    if not wait_if_running:
                        return job, actions
                    proc_status = self.runner.wait(
                        handle,
                        timeout_sec=self.timeout_sec,
                        poll_interval_sec=self.poll_interval_sec,
                    )
            else:
                proc_status = ProcessStatus(alive=False, exit_code=None, status_label="not_found")

            settled_job, next_att, sub_actions = self._settle_exited_attempt(
                job, latest_att, proc_status
            )
            actions.extend(sub_actions)
            if next_att is not None and wait_if_running:
                settled_job, loop_actions = self._launch_and_drive_loop(settled_job, next_att)
                actions.extend(loop_actions)
            return settled_job, actions

        # 情况 3：最新尝试已终态（如 INTERRUPTED）但 Job 尚未创建下一尝试或终结
        dummy_status = ProcessStatus(alive=False, exit_code=None, status_label="exited")
        assert latest_att is not None
        settled_job, next_att, sub_actions = self._settle_exited_attempt(
            job, latest_att, dummy_status
        )
        actions.extend(sub_actions)
        if next_att is not None and wait_if_running:
            settled_job, loop_actions = self._launch_and_drive_loop(settled_job, next_att)
            actions.extend(loop_actions)
        return settled_job, actions

    def get_runtime_status_for_run(
        self,
        *,
        session_id: str | None,
        run_id: str,
    ) -> dict[str, Any] | None:
        """结合 SQLite 作业记录与 psutil 实时指纹核验，返回指定 run_id 的运行时状态摘要。"""
        job = self.db.get_latest_job_by_run_id(run_id, session_id=session_id)
        if job is None:
            return None
        latest_att = self.db.get_latest_attempt(job.job_id)

        process_alive = False
        identity_mismatch = False
        if (
            latest_att is not None
            and latest_att.status == AttemptStatus.RUNNING
            and latest_att.pid is not None
            and latest_att.process_create_time is not None
        ):
            handle = ProcessHandle(
                pid=latest_att.pid,
                process_create_time=latest_att.process_create_time,
                command=list(latest_att.command),
                run_dir=Path(job.run_dir),
                stdout_log_path=Path(
                    latest_att.stdout_log_path or (Path(job.run_dir) / "runner_stdout.log")
                ),
                stderr_log_path=Path(
                    latest_att.stderr_log_path or (Path(job.run_dir) / "runner_stderr.log")
                ),
                started_at_utc=latest_att.started_at_utc or latest_att.created_at_utc,
                runner_type=latest_att.runner_type,
            )
            st = self.runner.inspect(handle)
            process_alive = st.alive
            identity_mismatch = st.identity_mismatch

        return {
            "job_id": job.job_id,
            "runtime_status": job.status.value,
            "attempt_count": job.attempt_count,
            "latest_attempt_status": latest_att.status.value if latest_att else None,
            "pid": latest_att.pid if latest_att else None,
            "process_alive": process_alive,
            "identity_mismatch": identity_mismatch,
            "failure_kind": job.failure_kind,
        }


class RecoveryManager:
    """两阶段会话重启恢复管理器（阶段 1 Reconciliation 状态对账 -> 阶段 2 Event Replay 事件重放）。"""

    def __init__(self, db: RuntimeDB, runtime: ManagedExperimentRuntime) -> None:
        self.db = db
        self.runtime = runtime

    def recover_session(
        self,
        session_id: str,
        *,
        wait_if_running: bool = True,
    ) -> RecoveryReport:
        """阶段 1：扫描并核对指定会话下全部未终态作业，将账本与物理现实对齐。"""
        session = self.db.get_session(session_id)
        if session is None:
            raise KeyError(f"无法恢复：数据库中不存在会话 '{session_id}'")

        incomplete_jobs = self.db.list_incomplete_jobs(session_id)
        self.db.record_event(
            session_id=session_id,
            event_type="recovery_started",
            payload={
                "session_status": session.status.value,
                "incomplete_job_ids": [j.job_id for j in incomplete_jobs],
            },
        )

        all_actions: list[RecoveryAction] = []
        resumed_attempts = 0
        adopted_processes = 0

        for job in incomplete_jobs:
            _, job_actions = self.runtime.reconcile_job(
                job.job_id,
                wait_if_running=wait_if_running,
            )
            for act in job_actions:
                all_actions.append(act)
                if act.action == "resume_from_checkpoint":
                    resumed_attempts += 1
                elif act.action in ("adopt_orphan_process", "adopt_running_process"):
                    adopted_processes += 1
                self.db.record_event(
                    session_id=session_id,
                    event_type="recovery_action",
                    job_id=act.job_id,
                    attempt_id=act.attempt_id,
                    payload={
                        "job_id": act.job_id,
                        "run_id": act.run_id,
                        "action": act.action,
                        "detail": act.detail,
                        "previous_status": act.previous_status,
                        "new_status": act.new_status,
                    },
                )

        report = RecoveryReport(
            session_id=session_id,
            actions=tuple(all_actions),
            jobs_reconciled=len(incomplete_jobs),
            resumed_attempts=resumed_attempts,
            adopted_processes=adopted_processes,
            duplicate_launches=0,
        )
        self.db.record_event(
            session_id=session_id,
            event_type="recovery_finished",
            payload={
                "jobs_reconciled": report.jobs_reconciled,
                "resumed_attempts": report.resumed_attempts,
                "adopted_processes": report.adopted_processes,
                "duplicate_launches": report.duplicate_launches,
            },
        )
        return report

    def recover_all_incomplete_sessions(
        self,
        *,
        wait_if_running: bool = True,
    ) -> list[RecoveryReport]:
        """批量扫描并恢复数据库中全部处于 RUNNING 的未终态会话。"""
        reports: list[RecoveryReport] = []
        for sess in self.db.list_incomplete_sessions():
            reports.append(
                self.recover_session(sess.session_id, wait_if_running=wait_if_running)
            )
        return reports

    def build_resume_state(self, session_id: str) -> SessionResumeState:
        """阶段 2：纯内存 Event Replay —— 按 seq 重放历史事件重建 messages 与 pending_tool_calls。

        注意：本方法零网络请求、零子进程启动，绝不重调历史 LLM 或重跑历史实验。
        """
        session = self.db.get_session(session_id)
        if session is None:
            raise KeyError(f"无法重建续跑状态：数据库中不存在会话 '{session_id}'")

        events = self.db.get_session_events(session_id)

        # 1. 以固化的 system_prompt 与 goal 初始化前缀，保证恢复后继续命中 LLM Prefix Cache
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": session.system_prompt},
            {"role": "user", "content": session.goal},
        ]

        last_llm_step = 0
        tool_calls_count = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_cache_hit_tokens = 0
        pending_map: dict[str, PendingToolCall] = {}
        terminal_final_answer: str | None = None

        # 2. 按 seq 严格顺序重放事件，还原上下文消息与尚未配对 tool_result 的挂起调用
        for ev in events:
            etype = ev.event_type
            payload = ev.payload

            if etype == "llm_response":
                step = int(payload.get("step") or 0)
                last_llm_step = max(last_llm_step, step)

                usage = payload.get("usage") or {}
                total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
                total_completion_tokens += int(usage.get("completion_tokens") or 0)
                total_cache_hit_tokens += int(usage.get("cache_hit_tokens") or 0)

                content = str(payload.get("content") or "")
                raw_tool_calls = payload.get("tool_calls") or []
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": content,
                }
                if raw_tool_calls:
                    assistant_msg["tool_calls"] = raw_tool_calls
                messages.append(assistant_msg)

                pending_map.clear()
                if raw_tool_calls:
                    terminal_final_answer = None
                    for tc in raw_tool_calls:
                        fn = tc.get("function") or {}
                        tc_id = str(tc.get("id") or "")
                        pending_map[tc_id] = PendingToolCall(
                            id=tc_id,
                            name=str(fn.get("name") or ""),
                            arguments_json=str(fn.get("arguments") or "{}"),
                            tool_call_logged=False,
                        )
                else:
                    terminal_final_answer = content

            elif etype == "tool_call":
                tool_calls_count += 1
                tc_id = str(payload.get("tool_call_id") or "")
                if tc_id in pending_map:
                    old = pending_map[tc_id]
                    pending_map[tc_id] = PendingToolCall(
                        id=old.id,
                        name=old.name,
                        arguments_json=old.arguments_json,
                        tool_call_logged=True,
                    )

            elif etype == "tool_result":
                tc_id = str(payload.get("tool_call_id") or "")
                result_obj = payload.get("result") or {}
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": json.dumps(result_obj, ensure_ascii=False),
                    }
                )
                pending_map.pop(tc_id, None)

        experiments_run = [j.run_id for j in self.db.list_session_jobs(session_id)]

        return SessionResumeState(
            session_id=session.session_id,
            goal=session.goal,
            system_prompt=session.system_prompt,
            messages=messages,
            pending_tool_calls=list(pending_map.values()),
            last_completed_step=last_llm_step,
            next_step=last_llm_step + 1,
            tool_calls_count=tool_calls_count,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_cache_hit_tokens=total_cache_hit_tokens,
            experiments_run=experiments_run,
            terminal_final_answer=terminal_final_answer,
        )
