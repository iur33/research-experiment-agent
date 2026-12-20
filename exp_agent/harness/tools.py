"""Agent Harness 工具注册表、同步/托管执行器与 6 个科研工具实现（兼容 V1 Baseline 与 S3 Managed Runtime）。

防泄漏与安全红线：
- 本模块严禁注册或调用 `worker/eval_test.py`，也不读取任何 `test_metrics.json`。
- `inspect_subject_errors` 在代码层强制校验 `split == "val"`。
- S2（V1 模式）使用 `SyncSubprocessExecutor` 同步拉起并脱敏 API Key；
- S3（Managed Runtime 默认模式）注入 `ManagedExperimentRuntime`，走 SQLite Write-Ahead 幂等、
  L1 进程防护与双类强杀恢复通道，同时保持 S2 同步路径完整保留供 S5 V1 vs V2 消融对比。
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import BaseModel, ValidationError

from exp_agent.config import ProjectConfig
from exp_agent.harness.schemas import (
    CompareExperimentsArgs,
    GetExperimentResultArgs,
    GetExperimentStatusArgs,
    InspectLogsArgs,
    InspectSubjectErrorsArgs,
    StartExperimentArgs,
    ToolExecutionResult,
    pydantic_to_openai_tool,
    validate_safe_run_id,
)

if TYPE_CHECKING:
    from exp_agent.runtime.recovery import ManagedExperimentRuntime

# 启动训练子进程时需要主动剥离的敏感环境变量名
SENSITIVE_ENV_KEYS = ("LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY")

CONFIG_SUMMARY_KEYS = (
    "lr",
    "epochs",
    "batch_size",
    "hidden_channels",
    "dropout",
    "weight_decay",
    "filter_ppg",
    "seed",
    "window_sec",
    "stride_sec",
)


def _resolve_run_dir(experiments_dir: Path, run_id: str) -> Path:
    """双重防路径穿越解析实验目录：正则校验 + 解析后父目录比对。"""
    safe_id = validate_safe_run_id(run_id)
    base = experiments_dir.resolve()
    target = (base / safe_id).resolve()
    if target.parent != base:
        raise ValueError(f"非法实验路径：{run_id}")
    return target


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    """安全读取 JSON 文件；若不存在则返回 None。"""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _format_validation_error(exc: ValidationError) -> str:
    """将 Pydantic ValidationError 整理成紧凑易读的字段级纠错提示，供 LLM 下一轮自修正。"""
    lines: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        msg = err.get("msg", "参数不合法")
        lines.append(f"- {loc}: {msg}")
    return "参数校验失败，请修正以下字段后重试：\n" + "\n".join(lines)


@dataclass(frozen=True)
class ExecutionOutcome:
    """单次训练脚本同步执行结果摘要。"""

    exit_code: int
    elapsed_sec: float
    command: list[str]
    stdout_tail: str = ""
    stderr_tail: str = ""


class ExperimentExecutor(Protocol):
    """训练脚本执行器协议（S2 同步实现，S3 替换为异步 Write-Ahead Runtime）。"""

    def execute(
        self,
        run_id: str,
        args: StartExperimentArgs,
        run_dir: Path,
    ) -> ExecutionOutcome: ...


class SyncSubprocessExecutor:
    """S2 同步本地子进程执行器：阻塞调用 `worker/train_ppg_hr.py` 并脱敏环境变量。"""

    def __init__(
        self,
        project_root: Path,
        python_executable: str | None = None,
        timeout_sec: int = 600,
    ) -> None:
        self.project_root = project_root.resolve()
        self.python_executable = python_executable or sys.executable
        self.timeout_sec = timeout_sec

    def build_command(
        self,
        run_id: str,
        args: StartExperimentArgs,
        run_dir: Path,
    ) -> list[str]:
        """根据校验后的超参构造 `worker/train_ppg_hr.py` 命令行参数列表。"""
        script_path = self.project_root / "worker" / "train_ppg_hr.py"
        cmd = [
            self.python_executable,
            str(script_path),
            "--run-id",
            run_id,
            "--lr",
            str(args.lr),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--hidden-channels",
            str(args.hidden_channels),
            "--dropout",
            str(args.dropout),
            "--weight-decay",
            str(args.weight_decay),
            "--seed",
            str(args.seed),
            "--checkpoint-every",
            str(args.checkpoint_every),
            "--filter-ppg" if args.filter_ppg else "--no-filter-ppg",
            "--output-dir",
            str(run_dir),
        ]
        if args.resume:
            cmd.append("--resume")
        return cmd

    def _build_sanitized_env(self) -> dict[str, str]:
        """复制当前环境变量并剥离所有大模型 API Key，强制子进程 UTF-8 输出。"""
        env = os.environ.copy()
        for key in SENSITIVE_ENV_KEYS:
            env.pop(key, None)
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    def execute(
        self,
        run_id: str,
        args: StartExperimentArgs,
        run_dir: Path,
    ) -> ExecutionOutcome:
        # 1. 构造训练命令与脱敏后的子进程环境
        cmd = self.build_command(run_id, args, run_dir)
        env = self._build_sanitized_env()
        t0 = time.perf_counter()

        # 2. 同步执行训练子进程并捕获退出码与尾部输出
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.project_root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_sec,
                check=False,
            )
            elapsed = round(time.perf_counter() - t0, 3)
            stdout_tail = "\n".join((proc.stdout or "").splitlines()[-20:])
            stderr_tail = "\n".join((proc.stderr or "").splitlines()[-20:])
            return ExecutionOutcome(
                exit_code=int(proc.returncode),
                elapsed_sec=elapsed,
                command=cmd,
                stdout_tail=stdout_tail,
                stderr_tail=stderr_tail,
            )
        except subprocess.TimeoutExpired:
            elapsed = round(time.perf_counter() - t0, 3)
            return ExecutionOutcome(
                exit_code=-1,
                elapsed_sec=elapsed,
                command=cmd,
                stderr_tail=f"训练子进程超时（超过 {self.timeout_sec} 秒）已被终止",
            )


@dataclass(frozen=True)
class RegisteredTool:
    """注册表中的单个工具元信息。"""

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[..., ToolExecutionResult]
    accepts_tool_call_id: bool = False


class ToolRegistry:
    """工具注册表与 4 层安全分发器（查表 -> JSON 解析 -> Pydantic 校验 -> 异常兜底）。"""

    def __init__(self) -> None:
        self.allowed_runs = None
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        name: str,
        description: str,
        args_model: type[BaseModel],
        handler: Callable[..., ToolExecutionResult],
        *,
        accepts_tool_call_id: bool = False,
    ) -> None:
        """注册单个工具，禁止同名重复覆盖。"""
        if name in self._tools:
            raise ValueError(f"工具 '{name}' 已注册，不允许重复覆盖")
        self._tools[name] = RegisteredTool(
            name=name,
            description=description,
            args_model=args_model,
            handler=handler,
            accepts_tool_call_id=accepts_tool_call_id,
        )

    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def openai_tools(self) -> list[dict[str, Any]]:
        """导出全部已注册工具的 OpenAI 原生 Function Calling 声明列表。"""
        return [
            pydantic_to_openai_tool(t.name, t.description, t.args_model)
            for t in self._tools.values()
        ]

    def dispatch(
        self,
        name: str,
        raw_arguments: str | dict[str, Any],
        *,
        tool_call_id: str | None = None,
    ) -> ToolExecutionResult:
        """统一入口：执行 4 层校验拦截并调用目标工具，任何单次错误均结构化返回而不崩主循环。"""
        # 1. 第 1 层：校验工具名是否已注册
        tool = self._tools.get(name)
        if tool is None:
            return ToolExecutionResult(
                ok=False,
                error_type="unknown_tool",
                error=f"未注册的工具 '{name}'。当前可用工具：{', '.join(self.tool_names())}",
            )

        # 2. 第 2 层：解析原始 JSON 字符串参数，确认顶层为 JSON 对象
        if isinstance(raw_arguments, str):
            text = raw_arguments.strip() or "{}"
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                return ToolExecutionResult(
                    ok=False,
                    error_type="invalid_json",
                    error=f"工具 '{name}' 的参数不是合法 JSON：{exc}",
                )
        else:
            parsed = raw_arguments

        if not isinstance(parsed, dict):
            return ToolExecutionResult(
                ok=False,
                error_type="invalid_json",
                error=(
                    f"工具 '{name}' 的参数顶层必须是 JSON 对象（dict），"
                    f"实际收到 {type(parsed).__name__}"
                ),
            )

        # 3. 第 3 层：使用 Pydantic v2 执行类型、范围与防注入校验
        try:
            validated_args = tool.args_model.model_validate(parsed)
        except ValidationError as exc:
            return ToolExecutionResult(
                ok=False,
                error_type="validation_error",
                error=_format_validation_error(exc),
            )

        if self.allowed_runs is not None:
            ids = getattr(validated_args, "run_ids", [])
            if (name != "start_experiment" or validated_args.resume) and getattr(
                validated_args, "run_id", None
            ):
                ids = [validated_args.run_id]
            if not set(ids).issubset(self.allowed_runs):
                return ToolExecutionResult(
                    ok=False, error_type="scope", error="只允许当前会话实验"
                )
        # 4. 第 4 层：执行实际工具函数并兜底未预期运行期异常（按需透传 tool_call_id 供幂等派生）
        try:
            if tool.accepts_tool_call_id:
                return tool.handler(validated_args, tool_call_id=tool_call_id)
            return tool.handler(validated_args)
        except Exception as exc:  # noqa: BLE001 - Harness 边界统一捕获防主循环崩溃
            return ToolExecutionResult(
                ok=False,
                error_type="runtime_error",
                error=f"工具 '{name}' 执行异常：{type(exc).__name__}: {exc}",
            )


class ResearchToolkit:
    """面向 BIDMC PPG 心率实验的 6 个科研工具集合与会话预算守门员。"""

    def __init__(
        self,
        experiments_dir: Path,
        executor: ExperimentExecutor,
        max_experiments: int = 5,
        session_prefix: str = "exp",
        *,
        managed_runtime: ManagedExperimentRuntime | None = None,
        session_id: str | None = None,
    ) -> None:
        if max_experiments < 1:
            raise ValueError("max_experiments 必须大于等于 1")
        if managed_runtime is not None and not session_id:
            raise ValueError("注入 managed_runtime 时必须同时指定 session_id")
        self.experiments_dir = experiments_dir.resolve()
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.executor = executor
        self.max_experiments = max_experiments
        self.session_prefix = validate_safe_run_id(session_prefix)
        self.managed_runtime = managed_runtime
        self.session_id = session_id
        self.experiments_started: list[str] = []
        self._auto_index = 0

        # S3 恢复启动时从 SQLite 同步已跑实验清单，保证摘要统计与预算一致
        if self.managed_runtime is not None and self.session_id is not None:
            self._sync_started_runs_from_db()

    def _sync_started_runs_from_db(self) -> None:
        if self.managed_runtime is None or self.session_id is None:
            return
        db_runs = [
            j.run_id for j in self.managed_runtime.db.list_session_jobs(self.session_id)
        ]
        self.experiments_started.clear()
        self.experiments_started.extend(db_runs)

    def _generate_run_id(self) -> str:
        """生成不与现有目录冲突的递增实验编号。"""
        while True:
            self._auto_index += 1
            candidate = f"{self.session_prefix}_exp{self._auto_index:02d}"
            if not (self.experiments_dir / candidate).exists():
                return candidate

    def start_experiment(
        self,
        args: StartExperimentArgs,
        *,
        tool_call_id: str | None = None,
    ) -> ToolExecutionResult:
        """校验预算与防覆盖规则后，启动一次 PPG 心率估计训练（严格仅用 train/val）。"""
        # 0. S3 Managed Runtime 通道：委托给 Write-Ahead + 幂等 + L1 托管执行核
        if self.managed_runtime is not None and self.session_id is not None:
            raw_res = self.managed_runtime.submit_or_reuse_and_run(
                session_id=self.session_id,
                config=args.model_dump(),
                requested_run_id=args.run_id,
                run_id_generator=self._generate_run_id,
                max_experiments=self.max_experiments,
                tool_call_id=tool_call_id,
                explicit_idempotency_key=args.idempotency_key,
            )
            self._sync_started_runs_from_db()
            return ToolExecutionResult(
                ok=bool(raw_res.get("ok")),
                data=raw_res.get("data"),
                error_type=raw_res.get("error_type"),
                error=raw_res.get("error"),
            )

        # 以下为 S2 V1 Legacy 同步通道（保留供 S5 V1 vs V2 对照评测与既有单测回归）
        # 1. 实验预算守门：超限时拒绝继续烧算力
        if len(self.experiments_started) >= self.max_experiments:
            return ToolExecutionResult(
                ok=False,
                error_type="budget_exceeded",
                error=(
                    f"已达到本会话最大实验次数上限（{self.max_experiments} 次）。"
                    f"已运行实验：{self.experiments_started}。"
                    "请不要再启动新实验，改为汇总对比现有实验并输出最终报告。"
                ),
            )

        # 2. 解析 run_id 并校验续训前提或防误覆盖规则（前置失败不扣减预算）
        run_id = args.run_id or self._generate_run_id()
        run_dir = _resolve_run_dir(self.experiments_dir, run_id)

        if args.resume:
            latest_ckpt = run_dir / "checkpoints" / "latest.pt"
            if not latest_ckpt.exists():
                return ToolExecutionResult(
                    ok=False,
                    error_type="not_found",
                    error=f"无法断点续训 '{run_id}'：未找到 {latest_ckpt.name}",
                )
        elif (run_dir / "config.json").exists():
            return ToolExecutionResult(
                ok=False,
                error_type="already_exists",
                error=(
                    f"实验 '{run_id}' 已存在历史产物。为防误覆盖，请更换新的 run_id，"
                    "或显式传入 resume=true 从断点续训。"
                ),
            )

        # 3. 执行训练并计入本会话已消耗实验预算
        outcome = self.executor.execute(run_id=run_id, args=args, run_dir=run_dir)
        self.experiments_started.append(run_id)
        budget_used = len(self.experiments_started)
        budget_remaining = self.max_experiments - budget_used

        # 4. 读取落盘的 metrics.json 组装结构化摘要
        metrics = _load_json_if_exists(run_dir / "metrics.json")
        if metrics is None:
            return ToolExecutionResult(
                ok=False,
                error_type="runtime_error",
                error=(
                    f"训练进程异常退出（exit_code={outcome.exit_code}），"
                    f"且未产出 metrics.json。stderr 尾部：{outcome.stderr_tail or '(空)'}"
                ),
                data={
                    "run_id": run_id,
                    "exit_code": outcome.exit_code,
                    "elapsed_sec": outcome.elapsed_sec,
                    "budget_used": budget_used,
                    "budget_remaining": budget_remaining,
                },
            )

        status = str(metrics.get("status", "unknown"))
        data: dict[str, Any] = {
            "run_id": run_id,
            "status": status,
            "exit_code": outcome.exit_code,
            "diverged": bool(metrics.get("diverged", False)),
            "divergence_reason": metrics.get("divergence_reason"),
            "split_evaluated": metrics.get("split_evaluated", "val"),
            "epochs_completed": metrics.get("epochs_completed"),
            "target_epochs": metrics.get("target_epochs"),
            "resumed_from_epoch": metrics.get("resumed_from_epoch"),
            "best_epoch": metrics.get("best_epoch"),
            "best_val_mae": metrics.get("best_val_mae"),
            "best_val_rmse": metrics.get("best_val_rmse"),
            "final_val_mae": metrics.get("final_val_mae"),
            "elapsed_sec": outcome.elapsed_sec,
            "idempotency_key": args.idempotency_key,
            "budget_used": budget_used,
            "budget_remaining": budget_remaining,
        }
        if data["diverged"]:
            data["hint"] = (
                "本次训练发生梯度发散，建议先调用 inspect_logs 查看日志再调低 lr。"
            )
        elif outcome.exit_code != 0:
            data["stderr_tail"] = outcome.stderr_tail

        return ToolExecutionResult(ok=True, data=data)

    def get_experiment_status(
        self, args: GetExperimentStatusArgs
    ) -> ToolExecutionResult:
        """查询实验目录、运行状态与 Checkpoint 产物是否存在（S3 融合 SQLite 与实时进程存活态）。"""
        run_dir = _resolve_run_dir(self.experiments_dir, args.run_id)
        runtime_info = (
            self.managed_runtime.get_runtime_status_for_run(
                session_id=self.session_id,
                run_id=args.run_id,
            )
            if self.managed_runtime is not None
            else None
        )

        if not run_dir.exists() and runtime_info is None:
            return ToolExecutionResult(
                ok=False,
                error_type="not_found",
                error=f"未找到实验 '{args.run_id}' 的产物目录",
            )

        config = (
            _load_json_if_exists(run_dir / "config.json") if run_dir.exists() else None
        )
        metrics = (
            _load_json_if_exists(run_dir / "metrics.json") if run_dir.exists() else None
        )

        if metrics is not None:
            status = str(metrics.get("status", "unknown"))
        elif runtime_info is not None:
            status = str(runtime_info["runtime_status"]).lower()
        elif config is not None:
            status = "incomplete"
        else:
            status = "unknown"

        payload: dict[str, Any] = {
            "run_id": args.run_id,
            "status": status,
            "epochs_completed": metrics.get("epochs_completed") if metrics else 0,
            "target_epochs": (
                metrics.get("target_epochs")
                if metrics
                else (config.get("epochs") if config else None)
            ),
            "has_config": config is not None,
            "has_metrics": metrics is not None,
            "has_subject_errors": (run_dir / "subject_errors.json").exists(),
            "has_log": (run_dir / "train.log").exists(),
            "has_latest_checkpoint": (run_dir / "checkpoints" / "latest.pt").exists(),
            "has_best_checkpoint": (run_dir / "checkpoints" / "best.pt").exists(),
        }
        if runtime_info is not None:
            payload.update(runtime_info)

        return ToolExecutionResult(ok=True, data=payload)

    def get_experiment_result(
        self, args: GetExperimentResultArgs
    ) -> ToolExecutionResult:
        """读取实验的精简超参配置、验证集核心指标与逐 epoch 训练曲线。"""
        run_dir = _resolve_run_dir(self.experiments_dir, args.run_id)
        metrics = _load_json_if_exists(run_dir / "metrics.json")
        if metrics is None:
            return ToolExecutionResult(
                ok=False,
                error_type="not_found",
                error=f"实验 '{args.run_id}' 缺少 metrics.json（可能未运行或中途中断）",
            )

        # 防泄漏双保险：确认产物明确属于验证集评估
        if metrics.get("split_evaluated", "val") != "val":
            return ToolExecutionResult(
                ok=False,
                error_type="security_violation",
                error="防泄漏拦截：get_experiment_result 仅允许读取 val 分区结果",
            )

        config_raw = _load_json_if_exists(run_dir / "config.json") or {}
        config_summary = {
            k: config_raw[k] for k in CONFIG_SUMMARY_KEYS if k in config_raw
        }

        return ToolExecutionResult(
            ok=True,
            data={
                "run_id": args.run_id,
                "config": config_summary,
                "status": metrics.get("status"),
                "diverged": metrics.get("diverged", False),
                "divergence_reason": metrics.get("divergence_reason"),
                "split_evaluated": "val",
                "epochs_completed": metrics.get("epochs_completed"),
                "target_epochs": metrics.get("target_epochs"),
                "resumed_from_epoch": metrics.get("resumed_from_epoch"),
                "best_epoch": metrics.get("best_epoch"),
                "best_val_mae": metrics.get("best_val_mae"),
                "best_val_rmse": metrics.get("best_val_rmse"),
                "final_val_mae": metrics.get("final_val_mae"),
                "final_val_rmse": metrics.get("final_val_rmse"),
                "elapsed_sec": metrics.get("elapsed_sec"),
                "history": metrics.get("history", []),
            },
        )

    def inspect_logs(self, args: InspectLogsArgs) -> ToolExecutionResult:
        """按尾部行数与可选关键词检索 `train.log`，避免长日志直接塞爆上下文。"""
        run_dir = _resolve_run_dir(self.experiments_dir, args.run_id)
        log_path = run_dir / "train.log"
        if not log_path.exists():
            return ToolExecutionResult(
                ok=False,
                error_type="not_found",
                error=f"实验 '{args.run_id}' 缺少 train.log 日志文件",
            )

        from exp_agent.harness.context import log_slice

        total, hits, sliced = log_slice(log_path, args.keyword, args.tail_lines)
        return ToolExecutionResult(
            ok=True,
            data={
                "run_id": args.run_id,
                "keyword": args.keyword,
                "total_lines": total,
                "matched_lines": hits,
                "returned_lines": len(sliced),
                "lines": sliced,
            },
        )

    def inspect_subject_errors(
        self, args: InspectSubjectErrorsArgs
    ) -> ToolExecutionResult:
        """查看验证集分受试者误差排行榜（按 MAE 降序），支撑异常病人诊断。"""
        run_dir = _resolve_run_dir(self.experiments_dir, args.run_id)
        se_path = run_dir / "subject_errors.json"
        payload = _load_json_if_exists(se_path)
        if payload is None:
            return ToolExecutionResult(
                ok=False,
                error_type="not_found",
                error=f"实验 '{args.run_id}' 缺少 subject_errors.json",
            )

        # 防泄漏硬检查：绝不允许读取非 val 分区的受试者误差
        if payload.get("split") != "val":
            return ToolExecutionResult(
                ok=False,
                error_type="security_violation",
                error=(
                    f"防泄漏拦截：仅允许读取 val 分区受试者误差，"
                    f"实际为 {payload.get('split')!r}"
                ),
            )

        subjects = list(payload.get("subjects", []))
        subjects.sort(key=lambda row: float(row.get("mae", -1.0)), reverse=True)
        top_rows = subjects[: args.top_k]

        return ToolExecutionResult(
            ok=True,
            data={
                "run_id": args.run_id,
                "split": "val",
                "checkpoint": payload.get("checkpoint"),
                "total_subjects": len(subjects),
                "returned_subjects": len(top_rows),
                "subjects": top_rows,
            },
        )

    def compare_experiments(self, args: CompareExperimentsArgs) -> ToolExecutionResult:
        """横向汇总多组实验的超参与验证集核心指标，按 best_val_mae 从优到劣排序。"""
        # 1. 去重并保留传入顺序，逐个加载配置与指标（缺失实验不整体报错，标为 not_found）
        seen: set[str] = set()
        unique_ids: list[str] = []
        for rid in args.run_ids:
            if rid not in seen:
                seen.add(rid)
                unique_ids.append(rid)

        rows: list[dict[str, Any]] = []
        for rid in unique_ids:
            run_dir = _resolve_run_dir(self.experiments_dir, rid)
            config_raw = _load_json_if_exists(run_dir / "config.json") or {}
            metrics = _load_json_if_exists(run_dir / "metrics.json")

            if metrics and metrics.get("split_evaluated") != "val":
                return ToolExecutionResult(
                    ok=False, error_type="split_violation", error="仅允许验证集"
                )
            if metrics is None:
                rows.append(
                    {
                        "run_id": rid,
                        "status": "not_found" if not run_dir.exists() else "incomplete",
                        "best_val_mae": None,
                        "best_val_rmse": None,
                        "best_epoch": None,
                        "elapsed_sec": None,
                        "config": {
                            k: config_raw[k]
                            for k in CONFIG_SUMMARY_KEYS
                            if k in config_raw
                        },
                    }
                )
                continue

            rows.append(
                {
                    "run_id": rid,
                    "status": metrics.get("status"),
                    "diverged": bool(metrics.get("diverged", False)),
                    "best_val_mae": metrics.get("best_val_mae"),
                    "best_val_rmse": metrics.get("best_val_rmse"),
                    "final_val_mae": metrics.get("final_val_mae"),
                    "best_epoch": metrics.get("best_epoch"),
                    "epochs_completed": metrics.get("epochs_completed"),
                    "elapsed_sec": metrics.get("elapsed_sec"),
                    "config": {
                        k: config_raw[k] for k in CONFIG_SUMMARY_KEYS if k in config_raw
                    },
                }
            )

        # 2. 按有效 best_val_mae 升序排序（发散或缺失指标排在末尾）
        def _sort_key(row: dict[str, Any]) -> tuple[int, float]:
            val = row.get("best_val_mae")
            if isinstance(val, (int, float)) and math.isfinite(val):
                return (0, float(val))
            return (1, float("inf"))

        rows.sort(key=_sort_key)
        best_run_id = (
            rows[0]["run_id"]
            if rows and rows[0].get("best_val_mae") is not None
            else None
        )

        return ToolExecutionResult(
            ok=True,
            data={
                "count": len(rows),
                "best_run_id": best_run_id,
                "comparisons": rows,
            },
        )


def build_default_tool_registry(
    cfg: ProjectConfig,
    max_experiments: int | None = None,
    session_prefix: str = "exp",
    executor: ExperimentExecutor | None = None,
    *,
    managed_runtime: ManagedExperimentRuntime | None = None,
    session_id: str | None = None,
) -> tuple[ToolRegistry, ResearchToolkit]:
    """装配默认的 6 个科研工具并返回 (ToolRegistry, ResearchToolkit)。"""
    # 1. 初始化执行器与科研工具实例（支持 S2 同步模式与 S3 Managed Runtime 模式）
    actual_executor = executor or SyncSubprocessExecutor(project_root=cfg.project_root)
    budget = (
        max_experiments
        if max_experiments is not None
        else cfg.max_experiments_per_session
    )
    toolkit = ResearchToolkit(
        experiments_dir=cfg.experiments_dir,
        executor=actual_executor,
        max_experiments=budget,
        session_prefix=session_prefix,
        managed_runtime=managed_runtime,
        session_id=session_id,
    )

    # 2. 集中注册 6 个允许 Agent 调用的工具（严禁注册 eval_test）
    registry = ToolRegistry()
    registry.register(
        name="start_experiment",
        description=(
            "在 BIDMC 训练集与验证集（严格排除测试集）上运行一次轻量 1D-CNN 心率估计训练，"
            "支持超参调整、0.5-8.0 Hz 带通滤波开关与断点续训，返回验证集核心指标摘要。"
        ),
        args_model=StartExperimentArgs,
        handler=toolkit.start_experiment,
        accepts_tool_call_id=True,
    )
    registry.register(
        name="get_experiment_status",
        description="查询指定 run_id 的实验状态、已完成 epoch 及 Checkpoint/日志产物是否存在。",
        args_model=GetExperimentStatusArgs,
        handler=toolkit.get_experiment_status,
    )
    registry.register(
        name="get_experiment_result",
        description="读取指定 run_id 的超参配置、验证集最佳/最终 MAE/RMSE 以及逐 epoch 训练曲线。",
        args_model=GetExperimentResultArgs,
        handler=toolkit.get_experiment_result,
    )
    registry.register(
        name="inspect_logs",
        description="按尾部行数或关键词检索指定 run_id 的 train.log 训练日志片段（含报错与发散原因）。",
        args_model=InspectLogsArgs,
        handler=toolkit.inspect_logs,
    )
    registry.register(
        name="inspect_subject_errors",
        description="查看指定 run_id 在验证集上的分受试者误差明细（按 MAE 从高到低排序，含 bias 偏差方向）。",
        args_model=InspectSubjectErrorsArgs,
        handler=toolkit.inspect_subject_errors,
    )
    registry.register(
        name="compare_experiments",
        description="横向对比多个 run_id 的超参配置与验证集指标，按 best_val_mae 从低到高排序。",
        args_model=CompareExperimentsArgs,
        handler=toolkit.compare_experiments,
    )
    if managed_runtime is not None:
        registry.allowed_runs = toolkit.experiments_started
        from exp_agent.harness.guardrails import facts
        from exp_agent.harness.schemas import AnalysisArgs
        from exp_agent.runtime.runner_docker import DockerSandboxRunner

        def analyze(args):
            if not set(args.input_job_ids).issubset(toolkit.experiments_started):
                raise ValueError("只能使用当前会话的验证结果")
            data = {
                rid: facts(toolkit.experiments_dir, rid) for rid in args.input_job_ids
            }
            result = DockerSandboxRunner(cfg.sandbox_artifacts_dir).run(args.code, data)
            return ToolExecutionResult(ok=result["exit"] == 0, data=result)

        registry.register(
            "run_sandboxed_analysis",
            "断网 CPU 容器运行 Python，data[run_id] 为验证 metrics，可以保存 plot.png 或 result.json。容器不可用时改用已有只读工具。",
            AnalysisArgs,
            analyze,
        )
    return registry, toolkit
