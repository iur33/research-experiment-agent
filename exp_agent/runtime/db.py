"""SQLite 单一权威存储（SSOT）与 ACID 事务管理模块（S3）。

设计说明（对齐 ADR-003 / ADR-004）：
- 使用单一 SQLite 数据库文件（默认 `runs/runtime.db`）统一维护四张核心表：
  `sessions`、`events`、`jobs`、`job_attempts`。
- 显式关闭 Python sqlite3 隐式事务（`isolation_level=None`），所有写操作统一经由
  `BEGIN IMMEDIATE ... COMMIT` 上下文执行，确保状态变更与事件日志在同一数据库事务内原子提交。
- 开启 `PRAGMA journal_mode=WAL`、`PRAGMA foreign_keys=ON` 与 `PRAGMA synchronous=FULL`，
  兼顾并发只读查询、外键完整性与强杀断电持久性。
- 提供 `SqliteEventSink` 平滑实现 S2 的 `EventSink` 协议，并提供 `export_session_jsonl()`
  从 SQLite 可重复导出 JSONL 轨迹视图，彻底消除双写状态分裂。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from exp_agent.harness.jsonl_log import export_events_to_jsonl
from exp_agent.runtime.models import (
    AttemptStatus,
    AttemptTrigger,
    EventRecord,
    JobAttemptRecord,
    JobRecord,
    JobStatus,
    SessionRecord,
    SessionStatus,
    new_attempt_id,
    new_job_id,
    session_status_from_summary,
    utc_now_iso,
    validate_attempt_transition,
    validate_job_transition,
)

# 四张权威表的完整 DDL 与复合约束
SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    system_prompt TEXT NOT NULL,
    model_id TEXT NOT NULL,
    temperature REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL,
    max_experiments INTEGER NOT NULL,
    max_steps INTEGER NOT NULL,
    current_step INTEGER NOT NULL DEFAULT 0,
    tool_calls_count INTEGER NOT NULL DEFAULT 0,
    total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
    total_completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_cache_hit_tokens INTEGER NOT NULL DEFAULT 0,
    final_answer TEXT,
    error_message TEXT,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    finished_at_utc TEXT
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    run_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    request_fingerprint TEXT NOT NULL,
    tool_call_id TEXT,
    is_resume_job INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    config_json TEXT NOT NULL,
    run_dir TEXT NOT NULL,
    latest_attempt_id TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    latest_checkpoint_path TEXT,
    metrics_path TEXT,
    failure_kind TEXT,
    error_message TEXT,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    finished_at_utc TEXT,
    UNIQUE(session_id, idempotency_key)
);

CREATE TABLE IF NOT EXISTS job_attempts (
    attempt_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(job_id),
    attempt_no INTEGER NOT NULL,
    status TEXT NOT NULL,
    trigger_reason TEXT NOT NULL,
    is_resume INTEGER NOT NULL DEFAULT 0,
    resumed_from_checkpoint TEXT,
    resumed_from_epoch INTEGER,
    runner_type TEXT NOT NULL DEFAULT 'local_subprocess',
    command_json TEXT NOT NULL,
    pid INTEGER,
    process_create_time REAL,
    exit_code INTEGER,
    stdout_log_path TEXT,
    stderr_log_path TEXT,
    error_message TEXT,
    created_at_utc TEXT NOT NULL,
    started_at_utc TEXT,
    finished_at_utc TEXT,
    UNIQUE(job_id, attempt_no)
);

CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    seq INTEGER NOT NULL,
    ts_utc TEXT NOT NULL,
    event_type TEXT NOT NULL,
    job_id TEXT REFERENCES jobs(job_id),
    attempt_id TEXT REFERENCES job_attempts(attempt_id),
    payload_json TEXT NOT NULL,
    UNIQUE(session_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_events_session_seq
    ON events(session_id, seq);

CREATE INDEX IF NOT EXISTS idx_jobs_session_status
    ON jobs(session_id, status);

CREATE INDEX IF NOT EXISTS idx_jobs_run_id
    ON jobs(run_id);

CREATE INDEX IF NOT EXISTS idx_attempts_job_no
    ON job_attempts(job_id, attempt_no);
"""


def _row_to_session(row: sqlite3.Row) -> SessionRecord:
    return SessionRecord(
        session_id=str(row["session_id"]),
        goal=str(row["goal"]),
        system_prompt=str(row["system_prompt"]),
        model_id=str(row["model_id"]),
        temperature=float(row["temperature"]),
        status=SessionStatus(str(row["status"])),
        max_experiments=int(row["max_experiments"]),
        max_steps=int(row["max_steps"]),
        current_step=int(row["current_step"]),
        tool_calls_count=int(row["tool_calls_count"]),
        total_prompt_tokens=int(row["total_prompt_tokens"]),
        total_completion_tokens=int(row["total_completion_tokens"]),
        total_cache_hit_tokens=int(row["total_cache_hit_tokens"]),
        final_answer=row["final_answer"],
        error_message=row["error_message"],
        created_at_utc=str(row["created_at_utc"]),
        updated_at_utc=str(row["updated_at_utc"]),
        finished_at_utc=row["finished_at_utc"],
    )


def _row_to_event(row: sqlite3.Row) -> EventRecord:
    return EventRecord(
        event_id=int(row["event_id"]),
        session_id=str(row["session_id"]),
        seq=int(row["seq"]),
        ts_utc=str(row["ts_utc"]),
        event_type=str(row["event_type"]),
        payload=json.loads(str(row["payload_json"])),
        job_id=row["job_id"],
        attempt_id=row["attempt_id"],
    )


def _row_to_job(row: sqlite3.Row) -> JobRecord:
    return JobRecord(
        job_id=str(row["job_id"]),
        session_id=str(row["session_id"]),
        run_id=str(row["run_id"]),
        idempotency_key=str(row["idempotency_key"]),
        request_fingerprint=str(row["request_fingerprint"]),
        tool_call_id=row["tool_call_id"],
        is_resume_job=bool(row["is_resume_job"]),
        status=JobStatus(str(row["status"])),
        config=json.loads(str(row["config_json"])),
        run_dir=str(row["run_dir"]),
        latest_attempt_id=row["latest_attempt_id"],
        attempt_count=int(row["attempt_count"]),
        max_attempts=int(row["max_attempts"]),
        latest_checkpoint_path=row["latest_checkpoint_path"],
        metrics_path=row["metrics_path"],
        failure_kind=row["failure_kind"],
        error_message=row["error_message"],
        created_at_utc=str(row["created_at_utc"]),
        updated_at_utc=str(row["updated_at_utc"]),
        finished_at_utc=row["finished_at_utc"],
    )


def _row_to_attempt(row: sqlite3.Row) -> JobAttemptRecord:
    return JobAttemptRecord(
        attempt_id=str(row["attempt_id"]),
        job_id=str(row["job_id"]),
        attempt_no=int(row["attempt_no"]),
        status=AttemptStatus(str(row["status"])),
        trigger_reason=AttemptTrigger(str(row["trigger_reason"])),
        is_resume=bool(row["is_resume"]),
        resumed_from_checkpoint=row["resumed_from_checkpoint"],
        resumed_from_epoch=(
            int(row["resumed_from_epoch"]) if row["resumed_from_epoch"] is not None else None
        ),
        runner_type=str(row["runner_type"]),
        command=json.loads(str(row["command_json"])),
        pid=int(row["pid"]) if row["pid"] is not None else None,
        process_create_time=(
            float(row["process_create_time"])
            if row["process_create_time"] is not None
            else None
        ),
        exit_code=int(row["exit_code"]) if row["exit_code"] is not None else None,
        stdout_log_path=row["stdout_log_path"],
        stderr_log_path=row["stderr_log_path"],
        error_message=row["error_message"],
        created_at_utc=str(row["created_at_utc"]),
        started_at_utc=row["started_at_utc"],
        finished_at_utc=row["finished_at_utc"],
    )


class RuntimeDB:
    """Managed Runtime 的 SQLite 单一事实源数据库封装。"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        """创建显式事务模式连接并启用 WAL、外键约束与强持久同步。"""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    @contextmanager
    def _read_connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """显式 BEGIN IMMEDIATE 写事务上下文：异常时完整回滚，正常退出原子提交。"""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """初始化 WAL 模式、FULL 持久同步以及四张核心表结构。"""
        # 1. 设置数据库级日志模式（WAL 持久化在库文件头中）与安全刷盘级别
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = FULL")
            # 2. 逐句执行建表与建索引语句，保持幂等可重复调用
            conn.execute("BEGIN IMMEDIATE")
            for stmt in SCHEMA_DDL.strip().split(";"):
                cleaned = stmt.strip()
                if cleaned:
                    conn.execute(cleaned)
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _insert_event_in_tx(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        event_type: str,
        payload: dict[str, Any],
        *,
        job_id: str | None = None,
        attempt_id: str | None = None,
        ts_utc: str | None = None,
    ) -> EventRecord:
        """在已持有写锁的事务内按会话严格递增 seq 追加一条事件。"""
        # 1. 在 BEGIN IMMEDIATE 写锁保护下计算下一个连续序号，杜绝并发跳号/撞号
        row = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM events WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        next_seq = int(row["next_seq"])
        now_ts = ts_utc or utc_now_iso()
        payload_json = json.dumps(payload, ensure_ascii=False)

        # 2. 插入事件行并返回强类型不可变记录
        cursor = conn.execute(
            """
            INSERT INTO events (
                session_id, seq, ts_utc, event_type, job_id, attempt_id, payload_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (session_id, next_seq, now_ts, event_type, job_id, attempt_id, payload_json),
        )
        return EventRecord(
            event_id=int(cursor.lastrowid),
            session_id=session_id,
            seq=next_seq,
            ts_utc=now_ts,
            event_type=event_type,
            payload=payload,
            job_id=job_id,
            attempt_id=attempt_id,
        )

    # ------------------------------------------------------------------
    # Session 与 Event 原子操作
    # ------------------------------------------------------------------

    def create_session(
        self,
        *,
        session_id: str,
        goal: str,
        system_prompt: str,
        model_id: str,
        max_experiments: int,
        max_steps: int,
        temperature: float = 0.0,
        tools: list[str] | None = None,
        emit_started_event: bool = False,
    ) -> tuple[SessionRecord, EventRecord | None]:
        """创建新的 RUNNING 会话，可选在同一事务内写入首条 session_started 事件。"""
        now_ts = utc_now_iso()
        with self.transaction() as conn:
            # 1. 写入 sessions 主表初始快照
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, goal, system_prompt, model_id, temperature, status,
                    max_experiments, max_steps, current_step, tool_calls_count,
                    total_prompt_tokens, total_completion_tokens, total_cache_hit_tokens,
                    final_answer, error_message, created_at_utc, updated_at_utc, finished_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, 0, 0, NULL, NULL, ?, ?, NULL)
                """,
                (
                    session_id,
                    goal,
                    system_prompt,
                    model_id,
                    float(temperature),
                    SessionStatus.RUNNING.value,
                    int(max_experiments),
                    int(max_steps),
                    now_ts,
                    now_ts,
                ),
            )

            # 2. 按需在同一事务内写入 session_started 事件（避免与 AgentLoop 重复）
            started_event: EventRecord | None = None
            if emit_started_event:
                started_event = self._insert_event_in_tx(
                    conn,
                    session_id=session_id,
                    event_type="session_started",
                    payload={
                        "goal": goal,
                        "max_steps": int(max_steps),
                        "max_experiments": int(max_experiments),
                        "tools": list(tools or []),
                    },
                    ts_utc=now_ts,
                )

            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return _row_to_session(row), started_event

    def record_event(
        self,
        session_id: str,
        event_type: str,
        payload: dict[str, Any],
        *,
        job_id: str | None = None,
        attempt_id: str | None = None,
    ) -> EventRecord:
        """单事务追加一条普通事件并刷新会话更新时间。"""
        now_ts = utc_now_iso()
        with self.transaction() as conn:
            event = self._insert_event_in_tx(
                conn,
                session_id=session_id,
                event_type=event_type,
                payload=payload,
                job_id=job_id,
                attempt_id=attempt_id,
                ts_utc=now_ts,
            )
            conn.execute(
                "UPDATE sessions SET updated_at_utc = ? WHERE session_id = ?",
                (now_ts, session_id),
            )
            return event

    def append_event_and_sync_session(
        self,
        session_id: str,
        event_type: str,
        payload: dict[str, Any],
        *,
        job_id: str | None = None,
        attempt_id: str | None = None,
    ) -> EventRecord:
        """在单一 ACID 事务内追加事件并同步更新 sessions 表的步数、Token 与终态。"""
        now_ts = utc_now_iso()
        with self.transaction() as conn:
            # 1. 先确认目标会话存在，防止写入孤立事件
            sess_row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if sess_row is None:
                raise KeyError(f"会话 '{session_id}' 不存在，无法写入事件 '{event_type}'")

            # 2. 追加事件行到 events 表
            event = self._insert_event_in_tx(
                conn,
                session_id=session_id,
                event_type=event_type,
                payload=payload,
                job_id=job_id,
                attempt_id=attempt_id,
                ts_utc=now_ts,
            )

            # 3. 按事件类型在同一事务内联动更新 sessions 状态与累计统计
            if event_type == "llm_response":
                usage = payload.get("usage") or {}
                step = int(payload.get("step") or 0)
                conn.execute(
                    """
                    UPDATE sessions
                    SET current_step = MAX(current_step, ?),
                        total_prompt_tokens = total_prompt_tokens + ?,
                        total_completion_tokens = total_completion_tokens + ?,
                        total_cache_hit_tokens = total_cache_hit_tokens + ?,
                        updated_at_utc = ?
                    WHERE session_id = ?
                    """,
                    (
                        step,
                        int(usage.get("prompt_tokens") or 0),
                        int(usage.get("completion_tokens") or 0),
                        int(usage.get("cache_hit_tokens") or 0),
                        now_ts,
                        session_id,
                    ),
                )
            elif event_type == "tool_call":
                conn.execute(
                    """
                    UPDATE sessions
                    SET tool_calls_count = tool_calls_count + 1,
                        updated_at_utc = ?
                    WHERE session_id = ?
                    """,
                    (now_ts, session_id),
                )
            elif event_type == "session_error":
                conn.execute(
                    """
                    UPDATE sessions
                    SET error_message = ?,
                        updated_at_utc = ?
                    WHERE session_id = ?
                    """,
                    (str(payload.get("error") or ""), now_ts, session_id),
                )
            elif event_type == "session_finished":
                final_status = session_status_from_summary(str(payload.get("status", "completed")))
                conn.execute(
                    """
                    UPDATE sessions
                    SET status = ?,
                        current_step = MAX(current_step, ?),
                        tool_calls_count = MAX(tool_calls_count, ?),
                        total_prompt_tokens = MAX(total_prompt_tokens, ?),
                        total_completion_tokens = MAX(total_completion_tokens, ?),
                        total_cache_hit_tokens = MAX(total_cache_hit_tokens, ?),
                        final_answer = ?,
                        error_message = COALESCE(?, error_message),
                        updated_at_utc = ?,
                        finished_at_utc = ?
                    WHERE session_id = ?
                    """,
                    (
                        final_status.value,
                        int(payload.get("steps_used") or 0),
                        int(payload.get("tool_calls_count") or 0),
                        int(payload.get("total_prompt_tokens") or 0),
                        int(payload.get("total_completion_tokens") or 0),
                        int(payload.get("total_cache_hit_tokens") or 0),
                        payload.get("final_answer"),
                        payload.get("error_message"),
                        now_ts,
                        now_ts,
                        session_id,
                    ),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET updated_at_utc = ? WHERE session_id = ?",
                    (now_ts, session_id),
                )

            return event

    def get_session(self, session_id: str) -> SessionRecord | None:
        """按 session_id 查询单个会话记录。"""
        with self._read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return _row_to_session(row) if row is not None else None

    def list_sessions(self, status: SessionStatus | None = None) -> list[SessionRecord]:
        """列出全部或指定状态的会话（按创建时间倒序）。"""
        with self._read_connection() as conn:
            if status is None:
                rows = conn.execute(
                    "SELECT * FROM sessions ORDER BY created_at_utc DESC, session_id DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM sessions
                    WHERE status = ?
                    ORDER BY created_at_utc DESC, session_id DESC
                    """,
                    (status.value,),
                ).fetchall()
            return [_row_to_session(r) for r in rows]

    def list_incomplete_sessions(self) -> list[SessionRecord]:
        """扫描所有未进入终态（status=RUNNING）的会话，供重启恢复使用。"""
        return self.list_sessions(status=SessionStatus.RUNNING)

    def get_session_events(self, session_id: str) -> list[EventRecord]:
        """按 seq 严格递增顺序读取某会话的全部事件记录。"""
        with self._read_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE session_id = ? ORDER BY seq ASC",
                (session_id,),
            ).fetchall()
            return [_row_to_event(r) for r in rows]

    def export_session_jsonl(self, session_id: str, export_path: Path) -> Path:
        """从 SQLite 权威事件表确定性导出 JSONL 轨迹视图（可重复生成）。"""
        # 1. 确认目标会话存在，避免把拼写错误的 session_id 导成空文件
        if self.get_session(session_id) is None:
            raise KeyError(f"无法导出轨迹：数据库中不存在会话 '{session_id}'")

        # 2. 按 seq 升序提取事件并原子写入目标 JSONL 文件
        events = self.get_session_events(session_id)
        return export_events_to_jsonl([ev.to_jsonl_dict() for ev in events], export_path)

    # ------------------------------------------------------------------
    # Job 与 JobAttempt 双身份 Write-Ahead 原子操作
    # ------------------------------------------------------------------

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._read_connection() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return _row_to_job(row) if row is not None else None

    def get_job_by_idempotency_key(
        self,
        session_id: str,
        idempotency_key: str,
    ) -> JobRecord | None:
        """按 (session_id, idempotency_key) 唯一约束精准查重。"""
        with self._read_connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM jobs
                WHERE session_id = ? AND idempotency_key = ?
                """,
                (session_id, idempotency_key),
            ).fetchone()
            return _row_to_job(row) if row is not None else None

    def get_latest_job_by_run_id(
        self,
        run_id: str,
        *,
        session_id: str | None = None,
    ) -> JobRecord | None:
        """查询指定 run_id 最近一次逻辑作业记录（可选限定在单个会话内）。"""
        with self._read_connection() as conn:
            if session_id is None:
                row = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE run_id = ?
                    ORDER BY created_at_utc DESC, rowid DESC
                    LIMIT 1
                    """,
                    (run_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE session_id = ? AND run_id = ?
                    ORDER BY created_at_utc DESC, rowid DESC
                    LIMIT 1
                    """,
                    (session_id, run_id),
                ).fetchone()
            return _row_to_job(row) if row is not None else None

    def list_session_jobs(self, session_id: str) -> list[JobRecord]:
        with self._read_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM jobs
                WHERE session_id = ?
                ORDER BY created_at_utc ASC, rowid ASC
                """,
                (session_id,),
            ).fetchall()
            return [_row_to_job(r) for r in rows]

    def list_incomplete_jobs(self, session_id: str | None = None) -> list[JobRecord]:
        """查询所有尚未终态（PENDING / RUNNING）的逻辑作业，供 RecoveryManager 扫描。"""
        with self._read_connection() as conn:
            if session_id is None:
                rows = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE status IN (?, ?)
                    ORDER BY created_at_utc ASC, rowid ASC
                    """,
                    (JobStatus.PENDING.value, JobStatus.RUNNING.value),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE session_id = ? AND status IN (?, ?)
                    ORDER BY created_at_utc ASC, rowid ASC
                    """,
                    (session_id, JobStatus.PENDING.value, JobStatus.RUNNING.value),
                ).fetchall()
            return [_row_to_job(r) for r in rows]

    def count_session_jobs(self, session_id: str) -> int:
        """统计某会话已提交的逻辑实验数量（作为持久化预算唯一事实源）。"""
        with self._read_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM jobs WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return int(row["cnt"])

    def get_attempt(self, attempt_id: str) -> JobAttemptRecord | None:
        with self._read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM job_attempts WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
            return _row_to_attempt(row) if row is not None else None

    def list_job_attempts(self, job_id: str) -> list[JobAttemptRecord]:
        with self._read_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM job_attempts
                WHERE job_id = ?
                ORDER BY attempt_no ASC
                """,
                (job_id,),
            ).fetchall()
            return [_row_to_attempt(r) for r in rows]

    def get_latest_attempt(self, job_id: str) -> JobAttemptRecord | None:
        with self._read_connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM job_attempts
                WHERE job_id = ?
                ORDER BY attempt_no DESC
                LIMIT 1
                """,
                (job_id,),
            ).fetchone()
            return _row_to_attempt(row) if row is not None else None

    def create_job_and_preparing_attempt(
        self,
        *,
        session_id: str,
        run_id: str,
        idempotency_key: str,
        request_fingerprint: str,
        config: dict[str, Any],
        run_dir: Path | str,
        command: list[str],
        stdout_log_path: Path | str,
        stderr_log_path: Path | str,
        tool_call_id: str | None = None,
        is_resume_job: bool = False,
        resumed_from_checkpoint: str | None = None,
        max_attempts: int = 3,
        runner_type: str = "local_subprocess",
    ) -> tuple[JobRecord, JobAttemptRecord]:
        """Write-Ahead 预写事务：先落盘 PENDING 作业与 PREPARING 尝试，再允许拉起进程。"""
        now_ts = utc_now_iso()
        job_id = new_job_id()
        attempt_id = new_attempt_id()
        config_json = json.dumps(config, ensure_ascii=False)
        command_json = json.dumps(command, ensure_ascii=False)
        run_dir_str = str(run_dir)
        stdout_str = str(stdout_log_path)
        stderr_str = str(stderr_log_path)

        with self.transaction() as conn:
            # 1. 插入逻辑作业主记录（受 UNIQUE(session_id, idempotency_key) 强约束保护）
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, session_id, run_id, idempotency_key, request_fingerprint,
                    tool_call_id, is_resume_job, status, config_json, run_dir,
                    latest_attempt_id, attempt_count, max_attempts,
                    latest_checkpoint_path, metrics_path, failure_kind, error_message,
                    created_at_utc, updated_at_utc, finished_at_utc
                )
                VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, 1, ?,
                    ?, NULL, NULL, NULL,
                    ?, ?, NULL
                )
                """,
                (
                    job_id,
                    session_id,
                    run_id,
                    idempotency_key,
                    request_fingerprint,
                    tool_call_id,
                    1 if is_resume_job else 0,
                    JobStatus.PENDING.value,
                    config_json,
                    run_dir_str,
                    attempt_id,
                    int(max_attempts),
                    resumed_from_checkpoint,
                    now_ts,
                    now_ts,
                ),
            )

            # 2. 插入第 1 次物理执行尝试记录（pid 尚未生成，状态为 PREPARING）
            conn.execute(
                """
                INSERT INTO job_attempts (
                    attempt_id, job_id, attempt_no, status, trigger_reason,
                    is_resume, resumed_from_checkpoint, resumed_from_epoch,
                    runner_type, command_json, pid, process_create_time,
                    exit_code, stdout_log_path, stderr_log_path, error_message,
                    created_at_utc, started_at_utc, finished_at_utc
                )
                VALUES (
                    ?, ?, 1, ?, ?,
                    ?, ?, NULL,
                    ?, ?, NULL, NULL,
                    NULL, ?, ?, NULL,
                    ?, NULL, NULL
                )
                """,
                (
                    attempt_id,
                    job_id,
                    AttemptStatus.PREPARING.value,
                    AttemptTrigger.INITIAL.value,
                    1 if is_resume_job else 0,
                    resumed_from_checkpoint,
                    runner_type,
                    command_json,
                    stdout_str,
                    stderr_str,
                    now_ts,
                ),
            )

            # 3. 在同一事务内追加 job_created 与 attempt_preparing 审计事件
            self._insert_event_in_tx(
                conn,
                session_id=session_id,
                event_type="job_created",
                job_id=job_id,
                attempt_id=attempt_id,
                payload={
                    "job_id": job_id,
                    "run_id": run_id,
                    "idempotency_key": idempotency_key,
                    "tool_call_id": tool_call_id,
                    "is_resume_job": is_resume_job,
                    "max_attempts": int(max_attempts),
                },
                ts_utc=now_ts,
            )
            self._insert_event_in_tx(
                conn,
                session_id=session_id,
                event_type="attempt_preparing",
                job_id=job_id,
                attempt_id=attempt_id,
                payload={
                    "job_id": job_id,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "attempt_no": 1,
                    "trigger_reason": AttemptTrigger.INITIAL.value,
                    "is_resume": is_resume_job,
                },
                ts_utc=now_ts,
            )
            conn.execute(
                "UPDATE sessions SET updated_at_utc = ? WHERE session_id = ?",
                (now_ts, session_id),
            )

            job_row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            att_row = conn.execute(
                "SELECT * FROM job_attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
            return _row_to_job(job_row), _row_to_attempt(att_row)

    def mark_attempt_running(
        self,
        attempt_id: str,
        *,
        pid: int,
        process_create_time: float,
        started_at_utc: str | None = None,
        adopted: bool = False,
    ) -> tuple[JobRecord, JobAttemptRecord]:
        """进程拉起（或孤儿认领）后，原子写入 PID + 进程创建时间并将状态推进至 RUNNING。"""
        now_ts = utc_now_iso()
        start_ts = started_at_utc or now_ts
        with self.transaction() as conn:
            # 1. 加载尝试与所属作业，并校验合法状态迁移
            att_row = conn.execute(
                "SELECT * FROM job_attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
            if att_row is None:
                raise KeyError(f"执行尝试 '{attempt_id}' 不存在")
            attempt = _row_to_attempt(att_row)

            job_row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (attempt.job_id,)
            ).fetchone()
            if job_row is None:
                raise KeyError(f"逻辑作业 '{attempt.job_id}' 不存在")
            job = _row_to_job(job_row)

            validate_attempt_transition(attempt.status, AttemptStatus.RUNNING)
            validate_job_transition(job.status, JobStatus.RUNNING)

            # 2. 更新尝试与作业状态并写入 attempt_started 事件
            conn.execute(
                """
                UPDATE job_attempts
                SET status = ?, pid = ?, process_create_time = ?, started_at_utc = ?
                WHERE attempt_id = ?
                """,
                (
                    AttemptStatus.RUNNING.value,
                    int(pid),
                    float(process_create_time),
                    start_ts,
                    attempt_id,
                ),
            )
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, latest_attempt_id = ?, updated_at_utc = ?
                WHERE job_id = ?
                """,
                (JobStatus.RUNNING.value, attempt_id, now_ts, job.job_id),
            )
            self._insert_event_in_tx(
                conn,
                session_id=job.session_id,
                event_type="attempt_started",
                job_id=job.job_id,
                attempt_id=attempt_id,
                payload={
                    "job_id": job.job_id,
                    "run_id": job.run_id,
                    "attempt_id": attempt_id,
                    "attempt_no": attempt.attempt_no,
                    "pid": int(pid),
                    "process_create_time": float(process_create_time),
                    "adopted": adopted,
                },
                ts_utc=now_ts,
            )
            conn.execute(
                "UPDATE sessions SET updated_at_utc = ? WHERE session_id = ?",
                (now_ts, job.session_id),
            )

            new_job = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job.job_id,)).fetchone()
            new_att = conn.execute(
                "SELECT * FROM job_attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
            return _row_to_job(new_job), _row_to_attempt(new_att)

    def mark_attempt_ended(
        self,
        attempt_id: str,
        *,
        status: AttemptStatus,
        exit_code: int | None = None,
        error_message: str | None = None,
        checkpoint_path: str | None = None,
    ) -> JobAttemptRecord:
        """结束单次物理尝试（例如标记为 INTERRUPTED / TIMED_OUT 准备下一轮续训）。"""
        now_ts = utc_now_iso()
        with self.transaction() as conn:
            att_row = conn.execute(
                "SELECT * FROM job_attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
            if att_row is None:
                raise KeyError(f"执行尝试 '{attempt_id}' 不存在")
            attempt = _row_to_attempt(att_row)

            job_row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (attempt.job_id,)
            ).fetchone()
            job = _row_to_job(job_row)

            validate_attempt_transition(attempt.status, status)

            conn.execute(
                """
                UPDATE job_attempts
                SET status = ?, exit_code = ?, error_message = ?, finished_at_utc = ?
                WHERE attempt_id = ?
                """,
                (status.value, exit_code, error_message, now_ts, attempt_id),
            )
            if checkpoint_path is not None:
                conn.execute(
                    """
                    UPDATE jobs
                    SET latest_checkpoint_path = ?, updated_at_utc = ?
                    WHERE job_id = ?
                    """,
                    (checkpoint_path, now_ts, job.job_id),
                )
            else:
                conn.execute(
                    "UPDATE jobs SET updated_at_utc = ? WHERE job_id = ?",
                    (now_ts, job.job_id),
                )

            event_type = (
                "attempt_completed"
                if status == AttemptStatus.SUCCEEDED
                else (
                    "attempt_interrupted"
                    if status in (AttemptStatus.INTERRUPTED, AttemptStatus.TIMED_OUT)
                    else "attempt_failed"
                )
            )
            self._insert_event_in_tx(
                conn,
                session_id=job.session_id,
                event_type=event_type,
                job_id=job.job_id,
                attempt_id=attempt_id,
                payload={
                    "job_id": job.job_id,
                    "run_id": job.run_id,
                    "attempt_id": attempt_id,
                    "attempt_no": attempt.attempt_no,
                    "status": status.value,
                    "exit_code": exit_code,
                    "error_message": error_message,
                    "checkpoint_path": checkpoint_path,
                },
                ts_utc=now_ts,
            )
            new_att = conn.execute(
                "SELECT * FROM job_attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
            return _row_to_attempt(new_att)

    def create_next_attempt(
        self,
        job_id: str,
        *,
        trigger_reason: AttemptTrigger,
        is_resume: bool,
        command: list[str],
        stdout_log_path: Path | str,
        stderr_log_path: Path | str,
        resumed_from_checkpoint: str | None = None,
        resumed_from_epoch: int | None = None,
        runner_type: str = "local_subprocess",
    ) -> tuple[JobRecord, JobAttemptRecord]:
        """在同一逻辑作业下创建新的 PREPARING 物理尝试（用于 A1 补跑或 B 断点续训）。"""
        now_ts = utc_now_iso()
        attempt_id = new_attempt_id()
        command_json = json.dumps(command, ensure_ascii=False)

        with self.transaction() as conn:
            # 1. 核对作业未进入终态且未超过 max_attempts 上限
            job_row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if job_row is None:
                raise KeyError(f"逻辑作业 '{job_id}' 不存在")
            job = _row_to_job(job_row)
            if job.is_terminal:
                raise ValueError(f"逻辑作业 '{job_id}' 已处于终态 {job.status.value}，不可新增尝试")
            if job.attempt_count >= job.max_attempts:
                raise ValueError(
                    f"逻辑作业 '{job_id}' 已达到最大尝试次数上限（{job.max_attempts}）"
                )

            next_no = job.attempt_count + 1

            # 2. 预写新一轮 PREPARING 尝试并更新作业计数器
            conn.execute(
                """
                INSERT INTO job_attempts (
                    attempt_id, job_id, attempt_no, status, trigger_reason,
                    is_resume, resumed_from_checkpoint, resumed_from_epoch,
                    runner_type, command_json, pid, process_create_time,
                    exit_code, stdout_log_path, stderr_log_path, error_message,
                    created_at_utc, started_at_utc, finished_at_utc
                )
                VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, NULL, NULL,
                    NULL, ?, ?, NULL,
                    ?, NULL, NULL
                )
                """,
                (
                    attempt_id,
                    job_id,
                    next_no,
                    AttemptStatus.PREPARING.value,
                    trigger_reason.value,
                    1 if is_resume else 0,
                    resumed_from_checkpoint,
                    resumed_from_epoch,
                    runner_type,
                    command_json,
                    str(stdout_log_path),
                    str(stderr_log_path),
                    now_ts,
                ),
            )
            conn.execute(
                """
                UPDATE jobs
                SET attempt_count = ?,
                    latest_attempt_id = ?,
                    latest_checkpoint_path = COALESCE(?, latest_checkpoint_path),
                    updated_at_utc = ?
                WHERE job_id = ?
                """,
                (next_no, attempt_id, resumed_from_checkpoint, now_ts, job_id),
            )

            # 3. 写入续训/恢复事件
            event_type = "attempt_resumed" if is_resume else "attempt_preparing"
            self._insert_event_in_tx(
                conn,
                session_id=job.session_id,
                event_type=event_type,
                job_id=job_id,
                attempt_id=attempt_id,
                payload={
                    "job_id": job_id,
                    "run_id": job.run_id,
                    "attempt_id": attempt_id,
                    "attempt_no": next_no,
                    "trigger_reason": trigger_reason.value,
                    "is_resume": is_resume,
                    "resumed_from_checkpoint": resumed_from_checkpoint,
                    "resumed_from_epoch": resumed_from_epoch,
                },
                ts_utc=now_ts,
            )

            new_job = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            new_att = conn.execute(
                "SELECT * FROM job_attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
            return _row_to_job(new_job), _row_to_attempt(new_att)

    def finalize_job(
        self,
        job_id: str,
        *,
        job_status: JobStatus,
        attempt_id: str | None = None,
        attempt_status: AttemptStatus | None = None,
        exit_code: int | None = None,
        metrics_path: str | None = None,
        latest_checkpoint_path: str | None = None,
        failure_kind: str | None = None,
        error_message: str | None = None,
        extra_payload: dict[str, Any] | None = None,
    ) -> JobRecord:
        """在单一事务内同步结算逻辑作业终态、对应物理尝试终态以及审计事件。"""
        now_ts = utc_now_iso()
        with self.transaction() as conn:
            job_row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if job_row is None:
                raise KeyError(f"逻辑作业 '{job_id}' 不存在")
            job = _row_to_job(job_row)
            validate_job_transition(job.status, job_status)

            # 1. 若同时传入了尚未终态的 attempt_id，则联动关闭该尝试
            target_attempt_id = attempt_id or job.latest_attempt_id
            if target_attempt_id is not None and attempt_status is not None:
                att_row = conn.execute(
                    "SELECT * FROM job_attempts WHERE attempt_id = ?",
                    (target_attempt_id,),
                ).fetchone()
                if att_row is not None:
                    attempt = _row_to_attempt(att_row)
                    if not attempt.is_terminal:
                        validate_attempt_transition(attempt.status, attempt_status)
                        conn.execute(
                            """
                            UPDATE job_attempts
                            SET status = ?, exit_code = COALESCE(?, exit_code),
                                error_message = COALESCE(?, error_message),
                                finished_at_utc = ?
                            WHERE attempt_id = ?
                            """,
                            (
                                attempt_status.value,
                                exit_code,
                                error_message,
                                now_ts,
                                target_attempt_id,
                            ),
                        )

            # 2. 更新逻辑作业终态与落盘产物指针
            conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    metrics_path = COALESCE(?, metrics_path),
                    latest_checkpoint_path = COALESCE(?, latest_checkpoint_path),
                    failure_kind = ?,
                    error_message = ?,
                    updated_at_utc = ?,
                    finished_at_utc = ?
                WHERE job_id = ?
                """,
                (
                    job_status.value,
                    metrics_path,
                    latest_checkpoint_path,
                    failure_kind,
                    error_message,
                    now_ts,
                    now_ts,
                    job_id,
                ),
            )

            # 3. 追加作业终态事件
            event_type = (
                "job_completed"
                if job_status == JobStatus.SUCCEEDED
                else ("job_cancelled" if job_status == JobStatus.CANCELLED else "job_failed")
            )
            payload: dict[str, Any] = {
                "job_id": job_id,
                "run_id": job.run_id,
                "status": job_status.value,
                "attempt_count": job.attempt_count,
                "metrics_path": metrics_path,
                "failure_kind": failure_kind,
                "error_message": error_message,
            }
            if extra_payload:
                payload.update(extra_payload)

            self._insert_event_in_tx(
                conn,
                session_id=job.session_id,
                event_type=event_type,
                job_id=job_id,
                attempt_id=target_attempt_id,
                payload=payload,
                ts_utc=now_ts,
            )
            conn.execute(
                "UPDATE sessions SET updated_at_utc = ? WHERE session_id = ?",
                (now_ts, job.session_id),
            )

            new_job = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return _row_to_job(new_job)


class SqliteEventSink:
    """实现 S2 `EventSink` 协议的 SQLite 事务事件槽（无缝接入 AgentLoop）。"""

    def __init__(self, db: RuntimeDB, session_id: str) -> None:
        self.db = db
        self.session_id = session_id

    def append(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """在单一 SQLite 事务内追加事件并同步会话状态，返回兼容 JSONL 的事件信封。"""
        event = self.db.append_event_and_sync_session(
            session_id=self.session_id,
            event_type=event_type,
            payload=payload,
        )
        return event.to_jsonl_dict()
