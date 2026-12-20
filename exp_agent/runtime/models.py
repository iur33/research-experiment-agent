"""Managed Runtime 核心状态机、双身份模型与不可变数据记录定义（S3）。

设计说明（对齐 ADR-003 / ADR-004）：
- 统一定义 Session / Job / Attempt 三层状态枚举与合法状态迁移规则，
  在状态写入 SQLite 前提前拦截非法跃迁（如终态作业被重新置为 RUNNING）。
- 严格区分逻辑实验身份（`job_id` / `run_id` / `idempotency_key`）与物理执行尝试
  （`attempt_id` / `attempt_no`），确保断点续训不会重复扣减实验预算，也不覆盖历史故障现场。
- 提供确定性请求指纹 `compute_request_fingerprint` 与幂等键派生 `derive_idempotency_key`，
  支撑重放防重跑与同键异参冲突检测。
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def utc_now_iso() -> str:
    """返回标准 UTC ISO-8601 时间戳字符串。"""
    return datetime.now(timezone.utc).isoformat()


def new_job_id() -> str:
    """生成全局唯一的逻辑作业编号（job_<12位十六进制>）。"""
    return f"job_{uuid.uuid4().hex[:12]}"


def new_attempt_id() -> str:
    """生成全局唯一的物理执行尝试编号（att_<12位十六进制>）。"""
    return f"att_{uuid.uuid4().hex[:12]}"


class SessionStatus(str, Enum):
    """Agent 会话顶层生命周期状态。"""

    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    MAX_STEPS_EXCEEDED = "MAX_STEPS_EXCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TERMINAL_SESSION_STATUSES: frozenset[SessionStatus] = frozenset(
    {
        SessionStatus.COMPLETED,
        SessionStatus.MAX_STEPS_EXCEEDED,
        SessionStatus.FAILED,
        SessionStatus.CANCELLED,
    }
)


def session_status_from_summary(summary_status: str) -> SessionStatus:
    """将 S2 AgentLoop SessionSummary 的小写状态名映射为标准 SessionStatus 枚举。"""
    mapping = {
        "running": SessionStatus.RUNNING,
        "completed": SessionStatus.COMPLETED,
        "max_steps_exceeded": SessionStatus.MAX_STEPS_EXCEEDED,
        "error": SessionStatus.FAILED,
        "failed": SessionStatus.FAILED,
        "cancelled": SessionStatus.CANCELLED,
    }
    normalized = summary_status.strip().lower()
    if normalized not in mapping:
        raise ValueError(f"无法识别的会话状态：{summary_status!r}")
    return mapping[normalized]


class JobStatus(str, Enum):
    """逻辑实验作业（`jobs` 表）状态机枚举。"""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TERMINAL_JOB_STATUSES: frozenset[JobStatus] = frozenset(
    {
        JobStatus.SUCCEEDED,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
    }
)

# 逻辑作业允许的状态迁移图（终态不可逆；RUNNING -> RUNNING 允许新 Attempt 断点续训）
ALLOWED_JOB_TRANSITIONS: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.PENDING: frozenset(
        {
            JobStatus.RUNNING,
            JobStatus.SUCCEEDED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        }
    ),
    JobStatus.RUNNING: frozenset(
        {
            JobStatus.RUNNING,
            JobStatus.SUCCEEDED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        }
    ),
    JobStatus.SUCCEEDED: frozenset(),
    JobStatus.FAILED: frozenset(),
    JobStatus.CANCELLED: frozenset(),
}


class AttemptStatus(str, Enum):
    """单次物理进程执行尝试（`job_attempts` 表）状态机枚举。"""

    PREPARING = "PREPARING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"
    TIMED_OUT = "TIMED_OUT"
    CANCELLED = "CANCELLED"


TERMINAL_ATTEMPT_STATUSES: frozenset[AttemptStatus] = frozenset(
    {
        AttemptStatus.SUCCEEDED,
        AttemptStatus.FAILED,
        AttemptStatus.INTERRUPTED,
        AttemptStatus.TIMED_OUT,
        AttemptStatus.CANCELLED,
    }
)

# 物理尝试允许的状态迁移图（PREPARING 允许在写 PID 前崩溃且已落盘 metrics 时直接结算终态）
ALLOWED_ATTEMPT_TRANSITIONS: dict[AttemptStatus, frozenset[AttemptStatus]] = {
    AttemptStatus.PREPARING: frozenset(
        {
            AttemptStatus.RUNNING,
            AttemptStatus.SUCCEEDED,
            AttemptStatus.FAILED,
            AttemptStatus.INTERRUPTED,
            AttemptStatus.CANCELLED,
        }
    ),
    AttemptStatus.RUNNING: frozenset(
        {
            AttemptStatus.SUCCEEDED,
            AttemptStatus.FAILED,
            AttemptStatus.INTERRUPTED,
            AttemptStatus.TIMED_OUT,
            AttemptStatus.CANCELLED,
        }
    ),
    AttemptStatus.SUCCEEDED: frozenset(),
    AttemptStatus.FAILED: frozenset(),
    AttemptStatus.INTERRUPTED: frozenset(),
    AttemptStatus.TIMED_OUT: frozenset(),
    AttemptStatus.CANCELLED: frozenset(),
}


class AttemptTrigger(str, Enum):
    """标识该次物理执行尝试的触发原因，便于审计与面试复盘。"""

    INITIAL = "initial"
    RECOVERY_NEVER_STARTED = "recovery_never_started"
    CHECKPOINT_RESUME = "checkpoint_resume"


def validate_job_transition(current: JobStatus, target: JobStatus) -> None:
    """校验逻辑作业状态迁移是否合法，非法迁移立即抛 ValueError。"""
    allowed = ALLOWED_JOB_TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise ValueError(f"非法的 Job 状态迁移：{current.value} -> {target.value}")


def validate_attempt_transition(current: AttemptStatus, target: AttemptStatus) -> None:
    """校验物理尝试状态迁移是否合法，非法迁移立即抛 ValueError。"""
    allowed = ALLOWED_ATTEMPT_TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise ValueError(f"非法的 Attempt 状态迁移：{current.value} -> {target.value}")


def compute_request_fingerprint(params: dict[str, Any]) -> str:
    """对实验入参做规范化 JSON 序列化并计算 SHA-256 指纹，用于幂等冲突校验。"""
    # 1. 排除幂等键本身，仅对决定实验语义的参数集合做规范化哈希
    normalized = {k: v for k, v in params.items() if k != "idempotency_key"}

    # 2. 按键字典序 + 紧凑分隔符序列化，保证相同参数无论键顺序如何都产出一致指纹
    canonical = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def derive_idempotency_key(
    explicit_key: str | None = None,
    tool_call_id: str | None = None,
    fallback_seed: str | None = None,
) -> str:
    """按优先级确定性派生幂等键：显式传参 > tool_call_id 派生 > 兜底标识。"""
    # 1. 优先采纳调用方（LLM 或测试）显式传入的幂等键
    if explicit_key is not None and explicit_key.strip():
        candidate = explicit_key.strip()
    # 2. 否则绑定本次原生 Tool Calling 的 tool_call_id，确保崩溃重放精准命中同一作业
    elif tool_call_id is not None and tool_call_id.strip():
        candidate = f"tc:{tool_call_id.strip()}"
    # 3. 脱离主循环的独立调用兜底生成稳定或唯一键
    elif fallback_seed is not None and fallback_seed.strip():
        candidate = f"auto:{fallback_seed.strip()}"
    else:
        candidate = f"auto:{uuid.uuid4().hex[:16]}"

    if len(candidate) > 128:
        raise ValueError(f"幂等键长度超过 128 字符上限：{len(candidate)}")
    return candidate


@dataclass(frozen=True)
class SessionRecord:
    """对应 SQLite `sessions` 表的不可变会话快照记录。"""

    session_id: str
    goal: str
    system_prompt: str
    model_id: str
    temperature: float
    status: SessionStatus
    max_experiments: int
    max_steps: int
    current_step: int
    tool_calls_count: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cache_hit_tokens: int
    final_answer: str | None
    error_message: str | None
    created_at_utc: str
    updated_at_utc: str
    finished_at_utc: str | None

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_SESSION_STATUSES


@dataclass(frozen=True)
class EventRecord:
    """对应 SQLite `events` 表的不可变事件记录。"""

    event_id: int
    session_id: str
    seq: int
    ts_utc: str
    event_type: str
    payload: dict[str, Any]
    job_id: str | None = None
    attempt_id: str | None = None

    def to_jsonl_dict(self) -> dict[str, Any]:
        """转换为与 S2 JSONL 轨迹格式兼容的标准事件信封字典。"""
        envelope: dict[str, Any] = {
            "seq": self.seq,
            "ts_utc": self.ts_utc,
            "session_id": self.session_id,
            "event_type": self.event_type,
            "payload": self.payload,
        }
        if self.job_id is not None:
            envelope["job_id"] = self.job_id
        if self.attempt_id is not None:
            envelope["attempt_id"] = self.attempt_id
        return envelope


@dataclass(frozen=True)
class JobRecord:
    """对应 SQLite `jobs` 表的逻辑实验作业记录。"""

    job_id: str
    session_id: str
    run_id: str
    idempotency_key: str
    request_fingerprint: str
    tool_call_id: str | None
    is_resume_job: bool
    status: JobStatus
    config: dict[str, Any]
    run_dir: str
    latest_attempt_id: str | None
    attempt_count: int
    max_attempts: int
    latest_checkpoint_path: str | None
    metrics_path: str | None
    failure_kind: str | None
    error_message: str | None
    created_at_utc: str
    updated_at_utc: str
    finished_at_utc: str | None

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_JOB_STATUSES


@dataclass(frozen=True)
class JobAttemptRecord:
    """对应 SQLite `job_attempts` 表的单次物理执行尝试记录。"""

    attempt_id: str
    job_id: str
    attempt_no: int
    status: AttemptStatus
    trigger_reason: AttemptTrigger
    is_resume: bool
    resumed_from_checkpoint: str | None
    resumed_from_epoch: int | None
    runner_type: str
    command: list[str]
    pid: int | None
    process_create_time: float | None
    exit_code: int | None
    stdout_log_path: str | None
    stderr_log_path: str | None
    error_message: str | None
    created_at_utc: str
    started_at_utc: str | None
    finished_at_utc: str | None

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_ATTEMPT_STATUSES


@dataclass(frozen=True)
class PendingToolCall:
    """Event Replay 识别出的“LLM 已发出但尚未落盘 tool_result”的挂起工具调用。"""

    id: str
    name: str
    arguments_json: str
    tool_call_logged: bool = False


@dataclass(frozen=True)
class SessionResumeState:
    """由 RecoveryManager 从 SQLite 事件流重放重建的会话续跑状态。"""

    session_id: str
    goal: str
    system_prompt: str
    messages: list[dict[str, Any]]
    pending_tool_calls: list[PendingToolCall] = field(default_factory=list)
    last_completed_step: int = 0
    next_step: int = 1
    tool_calls_count: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cache_hit_tokens: int = 0
    experiments_run: list[str] = field(default_factory=list)
    terminal_final_answer: str | None = None


@dataclass(frozen=True)
class RecoveryAction:
    """单次作业恢复对账的审计动作记录。"""

    job_id: str
    run_id: str
    action: str
    detail: str
    attempt_id: str | None = None
    previous_status: str | None = None
    new_status: str | None = None


@dataclass(frozen=True)
class RecoveryReport:
    """单个会话执行重启恢复对账后的结构化汇总报告。"""

    session_id: str
    actions: tuple[RecoveryAction, ...] = ()
    jobs_reconciled: int = 0
    resumed_attempts: int = 0
    adopted_processes: int = 0
    duplicate_launches: int = 0
