"""L1 受控本地子进程执行器（LocalSubprocessRunner，对齐 ADR-004 / ADR-005）。

设计说明与诚实边界：
- 本执行器面向受控白名单训练脚本（`worker/train_ppg_hr.py`），落实 5 项 L1 防护：
  1. 工作目录与实验产物目录白名单校验（防路径穿越写入项目外或敏感文件）；
  2. 子进程环境变量脱敏（主动剥离所有 LLM API Key 与 Secret/Token 变量）；
  3. 非阻塞 `subprocess.Popen` + 标准流文件重定向 + Windows `CREATE_NEW_PROCESS_GROUP`
     （防止父进程被强杀时子进程因管道破裂连带崩溃，确保场景 A 孤儿训练可存活完成）；
  4. 基于 `psutil` 采样并校验 `(pid, process_create_time)` 复合指纹，杜绝 Windows PID 复用误判误杀；
  5. 超时与取消时仅在指纹匹配后递归清理整棵进程树，并支持按唯一 `run_dir` 扫描认领孤儿进程。
- 口径边界：L1 属于受控本地脚本执行防护，不宣称为 OS/容器级文件系统或网络硬隔离（后者由 S4 L2 Docker 沙箱提供）。
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

import psutil

from exp_agent.runtime.models import utc_now_iso
from exp_agent.runtime.runner_base import ProcessHandle, ProcessStatus, RunCommandSpec

# 明确剥离的常见大模型凭据环境变量
EXPLICIT_SENSITIVE_ENV_KEYS: tuple[str, ...] = (
    "LLM_API_KEY",
    "OPENAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
)

# 按关键词模式额外拦截的敏感凭据后缀/子串（不误伤 Windows 系统常规变量）
SENSITIVE_ENV_SUBSTRINGS: tuple[str, ...] = (
    "API_KEY",
    "SECRET",
    "ACCESS_TOKEN",
    "PRIVATE_KEY",
)


def is_sensitive_env_key(key: str) -> bool:
    """判断环境变量名是否属于需要剥离的敏感凭据键。"""
    upper = key.upper()
    if upper in EXPLICIT_SENSITIVE_ENV_KEYS:
        return True
    return any(marker in upper for marker in SENSITIVE_ENV_SUBSTRINGS)


def build_sanitized_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """复制当前进程环境变量并剥离全部敏感凭据，同时强制子进程 UTF-8 无缓冲输出。"""
    # 1. 复制宿主机环境并剔除所有敏感 API Key / Secret 变量
    env = {k: v for k, v in os.environ.items() if not is_sensitive_env_key(k)}

    # 2. 合并允许透传的额外变量（同样拦截通过 extra_env 夹带敏感凭据）
    if extra_env:
        for k, v in extra_env.items():
            if not is_sensitive_env_key(k):
                env[k] = str(v)

    # 3. 统一编码与刷新行为，保证 Windows 端中文日志及时写入文件
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def read_log_tail(log_path: Path, max_lines: int = 20) -> str:
    """安全读取子进程日志文件末尾若干行，文件缺失时返回空字符串。"""
    if not log_path.exists():
        return ""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def _normalize_path_for_compare(path_str: str) -> str:
    """跨平台规范化路径字符串，避免 Windows 大小写与正反斜杠差异导致匹配漏判。"""
    try:
        resolved = str(Path(path_str).resolve())
    except OSError:
        resolved = path_str
    return os.path.normcase(os.path.normpath(resolved))


class LocalSubprocessRunner:
    """L1 受控本地子进程执行器（实现 `ExecutionRunner` 协议）。"""

    def __init__(
        self,
        project_root: Path,
        allowed_runs_dir: Path,
        *,
        create_time_tolerance_sec: float = 0.5,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.allowed_runs_dir = Path(allowed_runs_dir).resolve()
        self.create_time_tolerance_sec = float(create_time_tolerance_sec)

        # 仅缓存本进程实例亲手拉起的 Popen 句柄与已回收退出码（跨重启为空，自动切 psutil 路径）
        self._local_procs: dict[tuple[int, float], subprocess.Popen[Any]] = {}
        self._cached_exit_codes: dict[tuple[int, float], int] = {}

    @property
    def runner_type(self) -> str:
        return "local_subprocess"

    def _validate_spec(self, spec: RunCommandSpec) -> tuple[Path, Path, Path, Path]:
        """校验命令非空以及工作目录、实验目录和日志路径全部处于允许边界内。"""
        if not spec.command:
            raise ValueError("执行命令列表 command 不能为空")

        # 1. 工作目录必须位于项目根目录内
        cwd = Path(spec.cwd).resolve()
        if not cwd.is_relative_to(self.project_root):
            raise ValueError(
                f"工作目录越界拦截：{cwd} 不在允许的项目根目录 {self.project_root} 内"
            )

        # 2. 实验目录必须严格位于 allowed_runs_dir 下（不能等于目录根本身）
        run_dir = Path(spec.run_dir).resolve()
        if run_dir == self.allowed_runs_dir or not run_dir.is_relative_to(self.allowed_runs_dir):
            raise ValueError(
                f"实验目录越界拦截：{run_dir} 不在允许的实验根目录 {self.allowed_runs_dir} 内"
            )

        # 3. 标准输出与错误日志必须落在对应 run_dir 内，防止重定向覆写外部文件
        stdout_path = Path(spec.stdout_log_path).resolve()
        stderr_path = Path(spec.stderr_log_path).resolve()
        for label, log_path in (("stdout", stdout_path), ("stderr", stderr_path)):
            if not log_path.is_relative_to(run_dir):
                raise ValueError(
                    f"日志路径越界拦截：{label} 日志 {log_path} 必须位于实验目录 {run_dir} 内"
                )

        return cwd, run_dir, stdout_path, stderr_path

    def _verify_psutil_process(
        self,
        pid: int,
        expected_create_time: float,
    ) -> tuple[psutil.Process | None, bool, str]:
        """通过 (pid, process_create_time) 复合指纹核验系统进程是否为原训练进程。

        返回值：`(ps_proc_or_none, identity_mismatch, status_label)`
        """
        try:
            ps_proc = psutil.Process(pid)
            actual_ct = float(ps_proc.create_time())
        except psutil.NoSuchProcess:
            return None, False, "not_found"
        except psutil.AccessDenied:
            # 无法读取创建时间的特权进程必然不是当前用户拉起的训练脚本（视作 PID 已被复用）
            return None, True, "pid_reused_access_denied"
        except psutil.ZombieProcess:
            return None, False, "exited"

        if abs(actual_ct - expected_create_time) > self.create_time_tolerance_sec:
            return None, True, "pid_reused"

        try:
            if not ps_proc.is_running() or ps_proc.status() == psutil.STATUS_ZOMBIE:
                return None, False, "exited"
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            return None, False, "exited"
        except psutil.AccessDenied:
            return None, True, "pid_reused_access_denied"

        return ps_proc, False, "running"

    def is_same_process(self, pid: int, expected_create_time: float) -> bool:
        """便捷布尔接口：仅当 PID 存在且创建时间在容差内匹配时返回 True。"""
        ps_proc, _, _ = self._verify_psutil_process(pid, expected_create_time)
        return ps_proc is not None

    def start(self, spec: RunCommandSpec) -> ProcessHandle:
        """执行目录白名单校验与环境脱敏后，非阻塞拉起子进程并采样复合身份指纹。"""
        # 1. L1 路径白名单校验与脱敏环境构造
        cwd, run_dir, stdout_path, stderr_path = self._validate_spec(spec)
        run_dir.mkdir(parents=True, exist_ok=True)
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        env = build_sanitized_env(spec.extra_env)

        # 2. Windows 启用独立进程组 + 追加模式文件重定向（防父进程强杀导致子进程管道破裂）
        popen_kwargs: dict[str, Any] = {}
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        stdout_handle = stdout_path.open("a", encoding="utf-8", errors="replace")
        stderr_handle = stderr_path.open("a", encoding="utf-8", errors="replace")
        try:
            proc = subprocess.Popen(
                list(spec.command),
                cwd=str(cwd),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout_handle,
                stderr=stderr_handle,
                **popen_kwargs,
            )
        finally:
            # 子进程已继承底层 OS 文件句柄；父进程必须立即关闭以免 Windows 文件占锁
            stdout_handle.close()
            stderr_handle.close()

        # 3. 立即通过 psutil 采集内核级进程创建时间，生成跨重启复合指纹
        started_at_utc = utc_now_iso()
        try:
            create_time = float(psutil.Process(proc.pid).create_time())
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            create_time = time.time()

        key = (int(proc.pid), create_time)
        self._local_procs[key] = proc

        return ProcessHandle(
            pid=int(proc.pid),
            process_create_time=create_time,
            command=list(spec.command),
            run_dir=run_dir,
            stdout_log_path=stdout_path,
            stderr_log_path=stderr_path,
            started_at_utc=started_at_utc,
            runner_type=self.runner_type,
        )

    def inspect(self, handle: ProcessHandle) -> ProcessStatus:
        """检查进程实时状态：优先查本实例 Popen 缓存拿精确退出码，跨重启则走 psutil 指纹核验。"""
        key = (int(handle.pid), float(handle.process_create_time))

        # 1. 若是当前 Runner 实例亲手拉起的进程，优先用 Popen.poll() 回收并获取精确 exit_code
        local_proc = self._local_procs.get(key)
        if local_proc is not None:
            rc = local_proc.poll()
            if rc is None:
                return ProcessStatus(alive=True, exit_code=None, status_label="running")
            self._local_procs.pop(key, None)
            self._cached_exit_codes[key] = int(rc)
            return ProcessStatus(alive=False, exit_code=int(rc), status_label="exited")

        if key in self._cached_exit_codes:
            return ProcessStatus(
                alive=False,
                exit_code=self._cached_exit_codes[key],
                status_label="exited",
            )

        # 2. 跨进程重启或认领的孤儿句柄：必须通过 (pid, process_create_time) 核验防 PID 复用
        ps_proc, mismatch, label = self._verify_psutil_process(
            handle.pid, handle.process_create_time
        )
        if ps_proc is not None:
            return ProcessStatus(alive=True, exit_code=None, status_label="running")
        return ProcessStatus(
            alive=False,
            exit_code=None,
            identity_mismatch=mismatch,
            status_label=label,
        )

    def terminate(self, handle: ProcessHandle, *, grace_sec: float = 3.0) -> bool:
        """仅在核验 (pid, create_time) 完全匹配后递归终止进程树，绝不误杀复用 PID。"""
        # 1. 安全前置门槛：核验系统进程指纹，不匹配或已退出立刻返回 False
        ps_proc, _, _ = self._verify_psutil_process(handle.pid, handle.process_create_time)
        if ps_proc is None:
            return False

        # 2. 收集全部后代子进程（防止训练脚本派生的 DataLoader / 孙进程残留占显存）
        try:
            children = ps_proc.children(recursive=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            children = []
        targets = [*children, ps_proc]

        # 3. 先发温和终止信号，等待宽限期；仍有顽固残留再升级强制 kill
        for target in targets:
            try:
                target.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        _, alive = psutil.wait_procs(targets, timeout=max(0.1, float(grace_sec)))
        if alive:
            for target in alive:
                try:
                    target.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            psutil.wait_procs(alive, timeout=2.0)

        # 4. 若本实例仍持有 Popen 句柄，回收退出码避免僵尸态
        key = (int(handle.pid), float(handle.process_create_time))
        local_proc = self._local_procs.pop(key, None)
        if local_proc is not None:
            try:
                rc = local_proc.wait(timeout=2.0)
                self._cached_exit_codes[key] = int(rc)
            except subprocess.TimeoutExpired:
                pass

        return True

    def wait(
        self,
        handle: ProcessHandle,
        *,
        timeout_sec: float | None = None,
        poll_interval_sec: float = 0.2,
    ) -> ProcessStatus:
        """轮询等待进程结束；若超时则安全强杀整棵进程树并标记 timed_out=True。"""
        deadline = (
            time.monotonic() + float(timeout_sec) if timeout_sec is not None else None
        )
        sleep_step = max(0.02, float(poll_interval_sec))

        while True:
            status = self.inspect(handle)
            if not status.alive:
                return status

            if deadline is not None and time.monotonic() >= deadline:
                self.terminate(handle, grace_sec=2.0)
                return ProcessStatus(
                    alive=False,
                    exit_code=-1,
                    timed_out=True,
                    identity_mismatch=False,
                    status_label="timed_out",
                )

            time.sleep(sleep_step)

    def find_orphaned_process(
        self,
        run_dir: Path,
        *,
        command_hint: str | None = "train_ppg_hr.py",
        created_after_ts: float | None = None,
    ) -> ProcessHandle | None:
        """按唯一实验目录扫描活进程，用于崩溃点 A2（已起进程但写 PID 前崩溃）认领孤儿。

        Windows 工程防坑设计：
        1. 两段式懒过滤：先仅通过 `attrs=["pid", "name"]` 做快速系统快照过滤出 Python 进程，
           避免直接对全系统 300+ 受保护/挂起进程读取 `cmdline` 触发长达数十秒的内核阻塞；
        2. 顶层祖先优选：Windows `.venv\\Scripts\\python.exe` 会派生真实 `python.exe` 子进程且共享相同命令行，
           若父子同时命中同一 `run_dir`，优先认领最顶层匹配祖先（与 `Popen.pid` 保持一致）。
        """
        target_norm = _normalize_path_for_compare(str(run_dir))
        hint_lower = command_hint.lower() if command_hint else None
        my_pid = os.getpid()
        allowed_proc_names = {"python", "python3", "python.exe", "pythonw.exe"}

        matched_candidates: dict[int, tuple[int, float, list[str]]] = {}

        # 1. 第一阶段：仅拉取 pid 与 name 快速筛出 Python 进程，再按需读 create_time / cmdline / ppid
        for proc in psutil.process_iter(attrs=["pid", "name"]):
            try:
                info = proc.info
                pid = int(info["pid"])
                if pid == my_pid:
                    continue
                proc_name = str(info.get("name") or "").lower()
                if proc_name not in allowed_proc_names and not proc_name.startswith("python3."):
                    continue

                create_time = float(proc.create_time())
                if created_after_ts is not None and create_time < (created_after_ts - 2.0):
                    continue

                cmdline = proc.cmdline()
                if not cmdline:
                    continue
                ppid = int(proc.ppid())
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, TypeError):
                continue

            # 2. 命令特征过滤（如 train_ppg_hr.py）
            if hint_lower is not None and not any(
                hint_lower in str(arg).lower() for arg in cmdline
            ):
                continue

            # 3. 精准比对参数中是否指向当前唯一实验目录 run_dir（兼容 --output-dir <path> 与 =<path>）
            matched_dir = False
            for raw_arg in cmdline:
                arg_str = str(raw_arg)
                candidate = arg_str.split("=", 1)[1] if "=" in arg_str else arg_str
                if "\\" not in candidate and "/" not in candidate:
                    continue
                if _normalize_path_for_compare(candidate) == target_norm:
                    matched_dir = True
                    break
            if not matched_dir:
                continue

            matched_candidates[pid] = (ppid, create_time, [str(arg) for arg in cmdline])

        if not matched_candidates:
            return None

        # 4. 若同一 run_dir 命中多个父子 Python 进程（如 Windows .venv 重定向器 + 真实解释器），
        #    优先返回最顶层的匹配祖先（其 ppid 不在 matched_candidates 内），按启动时间最早择优
        top_level_pids = [
            pid for pid, (ppid, _, _) in matched_candidates.items() if ppid not in matched_candidates
        ]
        chosen_pid = min(
            top_level_pids or list(matched_candidates.keys()),
            key=lambda p: matched_candidates[p][1],
        )
        _, chosen_ct, chosen_cmd = matched_candidates[chosen_pid]

        resolved_dir = Path(run_dir).resolve()
        return ProcessHandle(
            pid=chosen_pid,
            process_create_time=chosen_ct,
            command=chosen_cmd,
            run_dir=resolved_dir,
            stdout_log_path=resolved_dir / "runner_stdout.log",
            stderr_log_path=resolved_dir / "runner_stderr.log",
            started_at_utc=utc_now_iso(),
            runner_type=self.runner_type,
        )
