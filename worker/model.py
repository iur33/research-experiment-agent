"""轻量级 1D-CNN PPG 心率估计模型。"""

from __future__ import annotations

import torch
from torch import nn


class PPGHeartRateCNN(nn.Module):
    """4 层下采样 1D-CNN，使感受野足以覆盖多个完整心跳周期。

    输入张量形状：(B, 1, L)，默认 L = 1000（125 Hz × 8 s）
    输出张量形状：(B,)，预测心率值（单位 bpm）
    """

    def __init__(
        self,
        hidden_channels: int = 32,
        dropout: float = 0.1,
        init_hr_bias: float = 85.0,
    ) -> None:
        super().__init__()
        c1 = hidden_channels
        c2 = hidden_channels * 2
        c3 = hidden_channels * 4

        # 1. 时序特征提取主干：4 次卷积 + 2 倍下采样，长度 1000 -> 62，覆盖连续多个心跳周期
        self.features = nn.Sequential(
            nn.Conv1d(1, c1, kernel_size=15, padding=7, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(c1, c2, kernel_size=11, padding=5, bias=False),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(c2, c3, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(c3, c3, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )

        # 2. 全局均值 + 最大池化：同时保留波形平均节律与显著收缩期波峰响应
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        # 3. 回归预测头：输出单个心率标量（bpm）
        head_in = c3 * 2
        head_mid = max(32, hidden_channels * 2)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(head_in, head_mid),
            nn.ReLU(inplace=True),
            nn.Linear(head_mid, 1),
        )
        # 将输出层偏置初始化在成人常见心率均值附近（~85 bpm），加快早期稳定收敛
        nn.init.constant_(self.head[-1].bias, init_hr_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        pooled = torch.cat([self.avg_pool(feat), self.max_pool(feat)], dim=1).squeeze(-1)
        return self.head(pooled).squeeze(-1)
