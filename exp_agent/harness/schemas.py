"""Agent Harness 工具入参校验 Schema 与统一返回模型。

设计说明：
- 使用 Pydantic v2 作为单一定义源：同时自动导出 OpenAI 原生 Tool Calling 所需的 JSON Schema，
  并在执行前对 LLM 传参执行严格的类型、数值范围与路径安全校验。
- 所有入参模型均设置 `extra="forbid"`，禁止 LLM 传入未定义的幻觉参数。
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# 仅允许安全标识符作为 run_id，彻底杜绝 "../" 等路径穿越风险
RUN_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


def validate_safe_run_id(value: str) -> str:
    """校验 run_id 仅包含字母、数字、下划线和连字符，防止目录穿越。"""
    cleaned = value.strip()
    if not RUN_ID_PATTERN.match(cleaned):
        raise ValueError(
            "run_id 必须以字母或数字开头，长度 1-64，且仅允许包含字母、数字、下划线(_)和连字符(-)"
        )
    return cleaned


class StartExperimentArgs(BaseModel):
    """`start_experiment` 工具入参模型（对应 worker/train_ppg_hr.py 的核心可调超参）。

    说明：S2 固定沿用 8s/4s 滑窗，不暴露 window_sec/stride_sec，确保不同实验的
    val_mae 是在同一批验证集窗口上计算、严格同口径可比。
    """

    model_config = ConfigDict(extra="forbid")

    run_id: str | None = Field(
        default=None,
        description="可选的实验编号（1-64 位字母/数字/下划线/连字符）。省略时由系统自动按序号生成。",
    )
    lr: float = Field(
        default=1e-3,
        gt=0.0,
        le=1.0,
        description="AdamW 优化器学习率，合法范围 (0, 1.0]。",
    )
    epochs: int = Field(
        default=10,
        ge=1,
        le=30,
        description="目标总训练轮数，合法范围 [1, 30]，默认 10。",
    )
    batch_size: int = Field(
        default=64,
        ge=16,
        le=256,
        description="训练批大小，合法范围 [16, 256]，默认 64。",
    )
    hidden_channels: int = Field(
        default=32,
        ge=8,
        le=128,
        description="1D-CNN 首层卷积通道数，合法范围 [8, 128]，默认 32。",
    )
    dropout: float = Field(
        default=0.1,
        ge=0.0,
        le=0.7,
        description="回归头 Dropout 比例，合法范围 [0.0, 0.7]，默认 0.1。",
    )
    weight_decay: float = Field(
        default=1e-4,
        ge=0.0,
        le=0.5,
        description="AdamW 权重衰减系数，合法范围 [0.0, 0.5]，默认 1e-4。",
    )
    filter_ppg: bool = Field(
        default=False,
        description="是否对 PPG 波形启用 0.5-8.0 Hz 零相位 Butterworth 带通滤波。",
    )
    seed: int = Field(
        default=42,
        ge=0,
        le=1_000_000,
        description="随机种子，默认 42。",
    )
    checkpoint_every: int = Field(
        default=5,
        ge=1,
        le=30,
        description="每隔多少 epoch 保存一次 checkpoints/latest.pt，默认 5。",
    )
    resume: bool = Field(
        default=False,
        description="是否从已有 run_id 的 checkpoints/latest.pt 断点续训（启用时必须指定 run_id）。",
    )
    idempotency_key: str | None = Field(
        default=None,
        max_length=128,
        description="可选的逻辑幂等键（S2 透传记入事件轨迹，S3 用于防重跑去重）。",
    )

    @field_validator("run_id")
    @classmethod
    def _check_run_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_safe_run_id(value)

    @model_validator(mode="after")
    def _check_resume_requires_run_id(self) -> StartExperimentArgs:
        if self.resume and not self.run_id:
            raise ValueError("启用 resume=True 时必须明确指定要续训的 run_id")
        return self


class GetExperimentStatusArgs(BaseModel):
    """`get_experiment_status` 工具入参模型。"""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., description="要查询运行状态与产物存在情况的实验编号。")

    @field_validator("run_id")
    @classmethod
    def _check_run_id(cls, value: str) -> str:
        return validate_safe_run_id(value)


class GetExperimentResultArgs(BaseModel):
    """`get_experiment_result` 工具入参模型。"""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(
        ..., description="要读取完整配置、验证集指标与训练曲线的实验编号。"
    )

    @field_validator("run_id")
    @classmethod
    def _check_run_id(cls, value: str) -> str:
        return validate_safe_run_id(value)


class InspectLogsArgs(BaseModel):
    """`inspect_logs` 工具入参模型。"""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., description="要检索 train.log 的实验编号。")
    tail_lines: int = Field(
        default=40,
        ge=1,
        le=200,
        description="返回末尾日志行数（在关键词过滤之后截取），合法范围 [1, 200]。",
    )
    keyword: str | None = Field(
        default=None,
        max_length=100,
        description="可选的过滤关键词（忽略大小写），例如 '错误'、'NaN'、'最佳'。",
    )

    @field_validator("run_id")
    @classmethod
    def _check_run_id(cls, value: str) -> str:
        return validate_safe_run_id(value)


class InspectSubjectErrorsArgs(BaseModel):
    """`inspect_subject_errors` 工具入参模型（仅限验证集受试者）。"""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., description="要查看验证集分受试者误差明细的实验编号。")
    top_k: int = Field(
        default=7,
        ge=1,
        le=20,
        description="返回 MAE 最高的前 top_k 名验证集受试者，合法范围 [1, 20]。",
    )

    @field_validator("run_id")
    @classmethod
    def _check_run_id(cls, value: str) -> str:
        return validate_safe_run_id(value)


class CompareExperimentsArgs(BaseModel):
    """`compare_experiments` 工具入参模型。"""

    model_config = ConfigDict(extra="forbid")

    run_ids: list[str] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="待横向对比的实验编号列表（1-20 个）。",
    )

    @field_validator("run_ids")
    @classmethod
    def _check_run_ids(cls, values: list[str]) -> list[str]:
        return [validate_safe_run_id(v) for v in values]


class ToolExecutionResult(BaseModel):
    """所有工具调用的统一结构化返回载体，直接序列化回传给 LLM。"""

    ok: bool
    data: dict[str, Any] | None = None
    error_type: str | None = None
    error: str | None = None

    def to_tool_message_content(self) -> str:
        """序列化为紧凑可读的 JSON 字符串，填入 role='tool' 消息的 content 字段。"""
        return json.dumps(self.model_dump(exclude_none=True), ensure_ascii=False)


def pydantic_to_openai_tool(
    name: str,
    description: str,
    args_model: type[BaseModel],
) -> dict[str, Any]:
    """将 Pydantic 入参模型转换为 OpenAI 兼容原生 Tool Calling 的工具声明字典。"""
    # 1. 由 Pydantic 自动生成标准 JSON Schema，移除冗余顶层 title 减少 Prompt 噪声
    schema = args_model.model_json_schema()
    schema.pop("title", None)

    # 2. 按 OpenAI Chat Completions tools 协议封装 function 声明
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": schema,
        },
    }


class AnalysisArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1, max_length=8000)
    input_job_ids: list[str] = Field(
        min_length=1, max_length=5, description="当前会话的 run_id 列表"
    )
