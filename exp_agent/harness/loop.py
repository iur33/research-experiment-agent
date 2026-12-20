"""Agent Harness ReAct 主控循环（支持 V1 从头运行与 S3 崩溃后 Event Replay 断点续跑）。

设计说明：
- 基于 OpenAI 原生 Tool Calling 驱动 Reason -> Act -> Observe 闭环，
  通过 `BaseLLMClient`、`ToolRegistry`、`EventSink` 三个抽象边界与外部依赖解耦。
- 本模块内部不直接调用 `print()`，而是通过可选回调 `on_event` 向 CLI 或未来 HTTP 服务推送进度。
- S3 新增 `resume_state: SessionResumeState | None` 入口：当服务崩溃重启时，先补完
  `pending_tool_calls`（凭 `tool_call_id` 触发 SQLite 幂等复用、零重复训练），
  再从 `next_step` 无缝续跑至任务完结；同时保持 S2 V1 Baseline 行为完全向后兼容。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from exp_agent.harness import context, guardrails
from exp_agent.harness.jsonl_log import EventSink
from exp_agent.harness.llm_client import BaseLLMClient
from exp_agent.harness.tools import ToolRegistry

if TYPE_CHECKING:
    from exp_agent.runtime.models import SessionResumeState


@dataclass(frozen=True)
class SessionSummary:
    """单次 Agent 实验会话结束后的结构化汇总结果。"""

    session_id: str
    goal: str
    status: str  # completed | max_steps_exceeded | error
    steps_used: int
    tool_calls_count: int
    experiments_run: list[str] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cache_hit_tokens: int = 0
    elapsed_sec: float = 0.0
    final_answer: str = ""
    error_message: str | None = None
    log_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "goal": self.goal,
            "status": self.status,
            "steps_used": self.steps_used,
            "tool_calls_count": self.tool_calls_count,
            "experiments_run": list(self.experiments_run),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_cache_hit_tokens": self.total_cache_hit_tokens,
            "elapsed_sec": self.elapsed_sec,
            "final_answer": self.final_answer,
            "error_message": self.error_message,
            "log_path": self.log_path,
        }


def build_default_system_prompt(max_experiments: int, max_steps: int) -> str:
    """构造面向 BIDMC PPG 心率估计任务的诊断式调参 System Prompt。"""
    return (
        "你是一名严谨的科研实验 Agent，负责在 PhysioNet BIDMC PPG 心率估计任务上通过"
        "假设驱动的诊断与调参降低验证集 MAE（val_mae，单位 bpm）。\n\n"
        "【硬性约束】\n"
        f"1. 本会话最多只能启动 {max_experiments} 次训练实验（start_experiment），总决策步数上限为 {max_steps} 步。\n"
        "2. 仅允许基于训练集与验证集（val）的实验反馈做决策，禁止尝试访问独立测试集。\n"
        "3. 严禁虚构或猜测任何未由工具实际返回过的 run_id、超参或指标数值；最终报告中的所有数字必须严格来自工具返回值。\n\n"
        "【推荐科研诊断闭环】\n"
        "1. 基线定位：优先运行 1 次默认基线实验（如 lr=1e-3, epochs=10, filter_ppg=False）。\n"
        "2. 曲线与分人诊断：实验完成后，调用 get_experiment_result 对比 train_mae 与 val_mae 曲线"
        "（判断欠拟合、过拟合或训练轮数是否足够），并调用 inspect_subject_errors 定位误差最高的验证集受试者与 bias 偏差方向。\n"
        "3. 控制变量迭代：基于观察提出明确假设，每次优先调整 1-2 个关键旋钮"
        "（例如开启 filter_ppg=True 做 0.5-8.0 Hz 带通滤波、调整 lr、增加 epochs 或使用 resume=True 断点续训、"
        "调整 hidden_channels / dropout / weight_decay / batch_size）。\n"
        "4. 异常容错：若实验返回 failed_diverged（梯度发散），先调用 inspect_logs 查看日志确认原因，再降低 lr 重新设计实验；"
        "若工具返回 validation_error，请按错误提示修正字段后重试。\n\n"
        "【收官交付要求】\n"
        "在实验预算用完或已找到较优方案准备结束时，请先调用 compare_experiments 横向对比本会话跑过的全部 run_id，"
        "再输出结构化中文最终报告，必须包含：\n"
        "- 实验对比表（run_id、关键超参、状态、best_val_mae、best_val_rmse）；\n"
        "- 关键诊断发现（训练/验证曲线趋势与高误差验证集受试者分析）；\n"
        "- 推荐的最优 run_id 及其验证集指标和后续改进建议。"
    )


class AgentLoop:
    """基于原生 Tool Calling 的单 Agent ReAct 主控循环。"""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        registry: ToolRegistry,
        event_sink: EventSink,
        *,
        max_steps: int = 20,
        max_experiments: int = 5,
        temperature: float = 0.0,
        system_prompt: str | None = None,
        evidence_dir: Path | None = None,
        token_limit: int = 160000,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps 必须大于等于 1")
        self.llm_client = llm_client
        self.registry = registry
        self.event_sink = event_sink
        self.max_steps = max_steps
        self.max_experiments = max_experiments
        self.temperature = temperature
        self.system_prompt = system_prompt or build_default_system_prompt(
            max_experiments=max_experiments,
            max_steps=max_steps,
        )
        self.evidence_dir = evidence_dir
        self.token_limit = token_limit
        self.on_event = on_event

    def _emit(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """写入持久化事件槽，并可选通知外部观察者（如 CLI 终端实时打印）。"""
        event = self.event_sink.append(event_type, payload)
        if self.on_event is not None:
            self.on_event(event_type, payload)
        return event

    def _execute_single_tool_call(
        self,
        *,
        step: int,
        tool_call_id: str,
        name: str,
        arguments_json: str,
        messages: list[dict[str, Any]],
        emit_tool_call_event: bool = True,
    ) -> bool:
        """分发单次工具调用、记录事件并回灌 role='tool' 消息；返回是否新增了一条 tool_call 事件。"""
        logged_call = False
        if emit_tool_call_event:
            self._emit(
                "tool_call",
                {
                    "step": step,
                    "tool_call_id": tool_call_id,
                    "name": name,
                    "arguments_json": arguments_json,
                },
            )
            logged_call = True

        t_tool = time.perf_counter()
        result = self.registry.dispatch(name, arguments_json, tool_call_id=tool_call_id)
        tool_elapsed = round(time.perf_counter() - t_tool, 3)

        self._emit(
            "tool_result",
            {
                "step": step,
                "tool_call_id": tool_call_id,
                "name": name,
                "ok": result.ok,
                "error_type": result.error_type,
                "elapsed_sec": tool_elapsed,
                "result": result.model_dump(exclude_none=True),
            },
        )

        if result.error_type == "budget_exceeded":
            self._emit(
                "budget_guard",
                {
                    "step": step,
                    "reason": "experiment_budget_exceeded",
                    "tool_name": name,
                },
            )

        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": result.to_tool_message_content(),
            }
        )
        return logged_call

    def run(
        self,
        goal: str,
        session_id: str,
        *,
        experiments_tracker: list[str] | None = None,
        log_path: Path | None = None,
        resume_state: SessionResumeState | None = None,
    ) -> SessionSummary:
        """执行完整多轮 ReAct 实验循环（支持传入 `resume_state` 从断点无缝续跑）。"""
        # 1. 初始化会话上下文、工具声明与计时/Token 累加器（区分首次启动 vs 崩溃恢复续跑）
        t0 = time.perf_counter()
        openai_tools = self.registry.openai_tools()
        tracked_runs = experiments_tracker if experiments_tracker is not None else []
        log_path_str = str(log_path) if log_path is not None else None

        def finish(draft):
            if self.evidence_dir is None:
                return "completed", draft
            ok, report = guardrails.publish(self.evidence_dir, tracked_runs)
            self._emit("finish_verified", {"ok": ok, "runs": list(tracked_runs)})
            return ("completed" if ok else "error"), report

        if resume_state is None:
            self._emit(
                "session_started",
                {
                    "goal": goal,
                    "max_steps": self.max_steps,
                    "max_experiments": self.max_experiments,
                    "tools": self.registry.tool_names(),
                },
            )
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": goal},
            ]
            steps_used = 0
            start_step = 1
            tool_calls_count = 0
            total_prompt_tokens = 0
            total_completion_tokens = 0
            total_cache_hit_tokens = 0
        else:
            # 1a. 断点续跑分支：直接复用 Event Replay 重建的消息前缀与累计统计
            messages = [dict(msg) for msg in resume_state.messages]
            steps_used = resume_state.last_completed_step
            start_step = max(1, resume_state.next_step)
            tool_calls_count = resume_state.tool_calls_count
            total_prompt_tokens = resume_state.total_prompt_tokens
            total_completion_tokens = resume_state.total_completion_tokens
            total_cache_hit_tokens = resume_state.total_cache_hit_tokens
            for rid in resume_state.experiments_run:
                if rid not in tracked_runs:
                    tracked_runs.append(rid)

            # 1b. 特殊边界：若上次崩溃前 LLM 已返回最终报告（无 tool_calls），直接收尾零额外开销
            if (
                resume_state.terminal_final_answer is not None
                and not resume_state.pending_tool_calls
            ):
                status, answer = finish(resume_state.terminal_final_answer)
                summary = SessionSummary(
                    session_id=session_id,
                    goal=goal,
                    status=status,
                    steps_used=steps_used,
                    tool_calls_count=tool_calls_count,
                    experiments_run=list(tracked_runs),
                    total_prompt_tokens=total_prompt_tokens,
                    total_completion_tokens=total_completion_tokens,
                    total_cache_hit_tokens=total_cache_hit_tokens,
                    elapsed_sec=round(time.perf_counter() - t0, 3),
                    final_answer=answer,
                    log_path=log_path_str,
                )
                self._emit("session_finished", summary.to_dict())
                return summary

            # 1c. 缝合挂起调用：补齐上次尚未写入 tool_result 的 pending_tool_calls（触发幂等复用）
            pending_step = max(1, resume_state.last_completed_step)
            for ptc in resume_state.pending_tool_calls:
                logged = self._execute_single_tool_call(
                    step=pending_step,
                    tool_call_id=ptc.id,
                    name=ptc.name,
                    arguments_json=ptc.arguments_json,
                    messages=messages,
                    emit_tool_call_event=not ptc.tool_call_logged,
                )
                if logged:
                    tool_calls_count += 1

        # 2. 主循环：交替执行 LLM 推理与工具调用，直至自然收敛或触发上限/异常
        stop_reason = "max_steps_exceeded"
        for step in range(start_step, self.max_steps + 1):
            if self.evidence_dir is not None:
                if total_prompt_tokens + total_completion_tokens >= self.token_limit:
                    stop_reason = "token_limit"
                    break
                if guardrails.repeated(messages):
                    stop_reason = "repeated_calls"
                    break
            self._emit(
                "llm_request",
                {
                    "step": step,
                    "message_count": len(messages),
                },
            )

            # 2.1 调用 LLM（捕获网络/鉴权等不可恢复异常，确保已有轨迹完整收尾）
            try:
                resp = self.llm_client.chat(
                    messages=context.compact(messages)
                    if self.evidence_dir
                    else messages,
                    tools=openai_tools,
                    temperature=self.temperature,
                )
            except Exception as exc:  # noqa: BLE001 - 统一兜底接口异常并记录终态事件
                err_msg = f"{type(exc).__name__}: {exc}"
                self._emit("session_error", {"step": step, "error": err_msg})
                summary = SessionSummary(
                    session_id=session_id,
                    goal=goal,
                    status="error",
                    steps_used=steps_used,
                    tool_calls_count=tool_calls_count,
                    experiments_run=list(tracked_runs),
                    total_prompt_tokens=total_prompt_tokens,
                    total_completion_tokens=total_completion_tokens,
                    total_cache_hit_tokens=total_cache_hit_tokens,
                    elapsed_sec=round(time.perf_counter() - t0, 3),
                    final_answer="",
                    error_message=err_msg,
                    log_path=log_path_str,
                )
                self._emit("session_finished", summary.to_dict())
                return summary

            steps_used = step
            total_prompt_tokens += resp.usage.prompt_tokens
            total_completion_tokens += resp.usage.completion_tokens
            total_cache_hit_tokens += resp.usage.cache_hit_tokens

            self._emit(
                "llm_response",
                {
                    "step": step,
                    "model": resp.model,
                    "finish_reason": resp.finish_reason,
                    "content": resp.content,
                    "tool_calls": [tc.to_openai_dict() for tc in resp.tool_calls],
                    "usage": resp.usage.to_dict(),
                },
            )

            # 将 assistant 消息写回上下文（带 tool_calls 时必须位于对应 role='tool' 之前）
            messages.append(resp.to_assistant_message())

            # 2.2 正常出口：模型未发起新的工具调用，直接输出最终报告
            if not resp.tool_calls:
                status, answer = finish(resp.content)
                summary = SessionSummary(
                    session_id=session_id,
                    goal=goal,
                    status=status,
                    steps_used=steps_used,
                    tool_calls_count=tool_calls_count,
                    experiments_run=list(tracked_runs),
                    total_prompt_tokens=total_prompt_tokens,
                    total_completion_tokens=total_completion_tokens,
                    total_cache_hit_tokens=total_cache_hit_tokens,
                    elapsed_sec=round(time.perf_counter() - t0, 3),
                    final_answer=answer,
                    log_path=log_path_str,
                )
                self._emit("session_finished", summary.to_dict())
                return summary

            # 2.3 工具执行分支：依次分发所有 tool_calls 并回灌 role='tool' 观测结果
            for tc in resp.tool_calls:
                tool_calls_count += 1
                self._execute_single_tool_call(
                    step=step,
                    tool_call_id=tc.id,
                    name=tc.name,
                    arguments_json=tc.arguments_json,
                    messages=messages,
                    emit_tool_call_event=True,
                )

        # 3. 步数护栏出口：达到 max_steps 仍未停止，强制终止防止死循环消耗 Token
        self._emit(
            "budget_guard",
            {
                "step": steps_used,
                "reason": stop_reason,
            },
        )
        summary = SessionSummary(
            session_id=session_id,
            goal=goal,
            status="max_steps_exceeded"
            if stop_reason == "max_steps_exceeded"
            else "error",
            steps_used=steps_used,
            tool_calls_count=tool_calls_count,
            experiments_run=list(tracked_runs),
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_cache_hit_tokens=total_cache_hit_tokens,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            final_answer=f"会话已停止（{stop_reason}）",
            log_path=log_path_str,
        )
        self._emit("session_finished", summary.to_dict())
        return summary
