"""最小 Append-only JSONL 会话事件日志（V1 Baseline）与 S3 轨迹导出视图。

设计说明（对齐 ADR-003）：
- S2（V1 基线）使用本模块的 `JsonlEventLogger` 直接追加写入 `runs/exports/<session_id>.jsonl`，
  每写入一条事件立即 `flush()`，确保进程中途异常退出时已完成步骤的轨迹完整保留。
- 上层 `AgentLoop` 仅依赖 `EventSink` 协议；从 S3 起可无缝替换为 `SqliteEventSink`
  单事务事件存储，并通过 `export_events_to_jsonl` 从 SQLite 可重复导出 JSONL 轨迹视图。
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol


class EventSink(Protocol):
    """事件记录抽象协议（隔离 S2 JSONL 落盘与 S3 SQLite 事务落盘）。"""

    def append(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        ...


def export_events_to_jsonl(
    events: Sequence[dict[str, Any]],
    log_path: Path,
) -> Path:
    """将标准事件字典列表原子导出为 UTF-8 JSONL 轨迹文件（供 S3 SQLite 导出视图使用）。"""
    # 1. 确保导出目录存在并准备同目录临时文件
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = log_path.with_suffix(log_path.suffix + ".tmp")

    # 2. 一次性序列化并通过 os.replace 原子替换目标文件，防止导出中途中断留下半截行
    lines = [json.dumps(ev, ensure_ascii=False) for ev in events]
    content = ("\n".join(lines) + "\n") if lines else ""
    tmp_path.write_text(content, encoding="utf-8", newline="\n")
    os.replace(tmp_path, log_path)
    return log_path


class JsonlEventLogger:
    """按行追加的 JSONL 会话事件日志器。"""

    def __init__(self, log_path: Path, session_id: str) -> None:
        self.log_path = log_path
        self.session_id = session_id
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # 若文件已存在则续接已有序号，避免重复打开同一会话日志时 seq 归零
        self._seq = self._count_existing_lines()

    def _count_existing_lines(self) -> int:
        if not self.log_path.exists():
            return 0
        with self.log_path.open("r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    def append(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """追加一条带自增序号和 UTC 时间戳的事件记录并立即刷盘。"""
        # 1. 构造标准化事件信封
        self._seq += 1
        event: dict[str, Any] = {
            "seq": self._seq,
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "session_id": self.session_id,
            "event_type": event_type,
            "payload": payload,
        }

        # 2. 以追加模式写入单行 UTF-8 JSON 并立即 flush，降低崩溃丢日志风险
        line = json.dumps(event, ensure_ascii=False)
        with self.log_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
            f.flush()
        return event

    def read_events(self) -> list[dict[str, Any]]:
        """按顺序回读当前 JSONL 文件中的全部事件（供测试、调试与评测使用）。"""
        if not self.log_path.exists():
            return []
        events: list[dict[str, Any]] = []
        with self.log_path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    events.append(json.loads(stripped))
        return events
