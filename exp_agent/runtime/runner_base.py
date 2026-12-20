"""可插拔执行器抽象接口（ExecutionRunner 协议，对齐 ADR-005）。

设计说明：
- 将底层“如何拉起进程、如何核对存活态、如何强杀进程树、如何扫描认领孤儿进程”
  收口为统一的 `ExecutionRunner` 协议，使上层 `RecoveryManager` 与执行环境彻底解耦。
- S3 实现 `LocalSubprocessRunner`（L1 受控本地进程防护，面向白名单 GPU 训练脚本）；
- S4 可在同一接口体系下扩展 `DockerSandboxRunner`（L2 容器沙箱，面向开放式诊断脚本）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class RunCommandSpec:
    """单次物理命令执行规范（包含路径约束目标与日志落盘路径）。"""

    command: list[str]
    cwd: Path
    run_dir: Path
    stdout_log_path: Path
    stderr_log_path: Path
    timeout_sec: int = 600
    extra_env: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ProcessHandle:
    """运行中子进程的跨重启身份凭证（核心为 PID + 进程创建时间复合指纹）。"""

    pid: int
    process_create_time: float
    command: list[str]
    run_dir: Path
    stdout_log_path: Path
    stderr_log_path: Path
    started_at_utc: str
    runner_type: str = "local_subprocess"


@dataclass(frozen=True)
class ProcessStatus:
    """对物理进程执行一次存活探查或等待后的结构化状态快照。"""

    alive: bool
    exit_code: int | None = None
    timed_out: bool = False
    identity_mismatch: bool = False
    status_label: str = ""


class ExecutionRunner(Protocol):
    """可插拔物理执行器协议（S3 L1 本地子进程 / S4 L2 容器沙箱共用契约）。"""

    @property
    def runner_type(self) -> str:
        """执行器类型标识（写入 `job_attempts.runner_type`，如 local_subprocess）。"""
        ...

    def start(self, spec: RunCommandSpec) -> ProcessHandle:
        """非阻塞拉起物理进程并立即返回包含 (pid, process_create_time) 的句柄。"""
        ...

    def inspect(self, handle: ProcessHandle) -> ProcessStatus:
        """核验指定进程句柄是否仍为原进程且存活，或已退出 / 发生 PID 复用。"""
        ...

    def wait(
        self,
        handle: ProcessHandle,
        *,
        timeout_sec: float | None = None,
        poll_interval_sec: float = 0.2,
    ) -> ProcessStatus:
        """托管等待进程结束；若超过 timeout_sec 则核验身份后安全强杀进程树。"""
        ...

    def terminate(self, handle: ProcessHandle, *, grace_sec: float = 3.0) -> bool:
        """仅在核验进程指纹匹配后安全终止进程树；若已退出或 PID 已复用则返回 False。"""
        ...

    def find_orphaned_process(
        self,
        run_dir: Path,
        *,
        command_hint: str | None = None,
        created_after_ts: float | None = None,
    ) -> ProcessHandle | None:
        """按唯一实验目录扫描系统活进程，认领“已拉起但未写 PID 前崩溃”的孤儿进程。"""
        ...
