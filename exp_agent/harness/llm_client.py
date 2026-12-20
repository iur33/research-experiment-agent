"""统一 OpenAI 兼容 LLM 适配器。

设计说明：
- 将 `openai` SDK 的请求/响应细节隔离在本模块内，上层 `AgentLoop` 仅依赖 `BaseLLMClient` 协议。
- 单元测试可直接注入本地 `FakeLLMClient` 零成本覆盖多轮循环与容错分支；
  生产运行通过修改 `.env` 即可一键切换不同 OpenAI 兼容模型。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Protocol

from exp_agent.config import ProjectConfig


@dataclass(frozen=True)
class ToolCall:
    """单次模型发起的原生工具调用请求。"""

    id: str
    name: str
    arguments_json: str

    def to_openai_dict(self) -> dict[str, Any]:
        """转换为写回 messages 历史时所需的标准 OpenAI tool_call 字典。"""
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments_json,
            },
        }


@dataclass(frozen=True)
class TokenUsage:
    """单次 LLM 调用的 Token 消耗统计（兼容前缀缓存命中字段）。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_hit_tokens: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
        }


@dataclass(frozen=True)
class LLMResponse:
    """标准化后的单轮 LLM 回复结果。"""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: TokenUsage = field(default_factory=TokenUsage)
    model: str = ""

    def to_assistant_message(self) -> dict[str, Any]:
        """构造可安全追加进对话上下文 `messages` 的 assistant 消息字典。"""
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": self.content,
        }
        if self.tool_calls:
            msg["tool_calls"] = [tc.to_openai_dict() for tc in self.tool_calls]
        return msg


class BaseLLMClient(Protocol):
    """LLM 客户端抽象协议（供真实客户端与离线单测 Fake 客户端共同实现）。"""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        ...


def _extract_token_usage(raw_usage: Any) -> TokenUsage:
    """从 SDK usage 对象提取标准 Token 统计，并兼容 DeepSeek / OpenAI 缓存命中字段。"""
    if raw_usage is None:
        return TokenUsage()

    prompt_tokens = int(getattr(raw_usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(raw_usage, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(raw_usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))

    # 优先读取 DeepSeek 顶层字段 prompt_cache_hit_tokens，若无则回退至 OpenAI prompt_tokens_details.cached_tokens
    cache_hit = getattr(raw_usage, "prompt_cache_hit_tokens", None)
    if cache_hit is None:
        details = getattr(raw_usage, "prompt_tokens_details", None)
        cache_hit = getattr(details, "cached_tokens", 0) if details is not None else 0

    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cache_hit_tokens=int(cache_hit or 0),
    )


class OpenAICompatibleLLMClient:
    """基于 OpenAI Python SDK 的通用兼容协议客户端（默认对接 DeepSeek）。"""

    def __init__(self, cfg: ProjectConfig) -> None:
        # 1. 校验真实 API Key 已配置（报错文案绝不打印密钥内容）
        if not cfg.llm_api_key or cfg.llm_api_key == "your_api_key_here":
            raise ValueError("未检测到有效的 LLM_API_KEY，请先在项目根目录 .env 中配置真实凭证")

        from openai import OpenAI

        self.model = cfg.llm_model_id
        self._client = OpenAI(
            api_key=cfg.llm_api_key,
            base_url=cfg.llm_base_url,
            timeout=cfg.llm_timeout,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """发起单次原生 Chat Completions 请求并返回标准化 `LLMResponse`。"""
        # 1. 组装请求参数：仅在传入非空 tools 时启用 tool_choice='auto'
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if os.getenv("LLM_DISABLE_THINKING") == "1":
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        # 2. 调用远端接口并提取首条候选消息
        resp = self._client.chat.completions.create(**kwargs)
        if not resp.choices:
            raise RuntimeError("LLM 接口返回空的 choices 列表")

        choice = resp.choices[0]
        message = choice.message

        # 3. 统一提取原生 tool_calls 与 Token 用量
        parsed_calls: list[ToolCall] = []
        for raw_tc in message.tool_calls or []:
            parsed_calls.append(
                ToolCall(
                    id=str(raw_tc.id),
                    name=str(raw_tc.function.name),
                    arguments_json=str(raw_tc.function.arguments or "{}"),
                )
            )

        return LLMResponse(
            content=str(message.content or ""),
            tool_calls=parsed_calls,
            finish_reason=str(choice.finish_reason or "stop"),
            usage=_extract_token_usage(getattr(resp, "usage", None)),
            model=str(getattr(resp, "model", None) or self.model),
        )
