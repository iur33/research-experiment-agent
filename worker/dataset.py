"""BIDMC PPG 波形与参考心率滑窗数据集模块。

由于 53 份 `*_Signals.csv` 存在 22 种不同列顺序且列名带前导空格，本模块统一剥离空格后
按列名精确读取 `PLETH`（125 Hz）与 `HR`（1 Hz）。

防泄漏隔离约定：
- `load_train_val_datasets()` 仅加载 `train` 与 `val`，供训练和调参调用；
- `load_test_dataset()` 单独隔离，仅供 `worker/eval_test.py` 在最终选型锁定后调用一次。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt
from torch.utils.data import Dataset

from worker.split_bidmc import load_split_manifest

SIGNALS_FS_HZ = 125
MIN_VALID_HR_BPM = 30.0
MAX_VALID_HR_BPM = 220.0
MIN_PPG_STD = 1e-6


def bandpass_filter_ppg(
    signal: np.ndarray,
    fs_hz: int = SIGNALS_FS_HZ,
    low_hz: float = 0.5,
    high_hz: float = 8.0,
    order: int = 4,
) -> np.ndarray:
    """对 PPG 波形执行零相位 Butterworth 带通滤波（默认 0.5–8.0 Hz），滤除基线漂移与高频噪声。"""
    nyquist = 0.5 * fs_hz
    sos = butter(order, [low_hz / nyquist, high_hz / nyquist], btype="bandpass", output="sos")
    return sosfiltfilt(sos, signal).astype(np.float32, copy=False)


@dataclass
class WindowStats:
    """单个数据分区的滑窗提取统计信息。"""

    split_name: str
    num_records: int
    num_subjects: int
    num_windows: int
    skipped_windows: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "split_name": self.split_name,
            "num_records": self.num_records,
            "num_subjects": self.num_subjects,
            "num_windows": self.num_windows,
            "skipped_windows": self.skipped_windows,
        }


class PPGWindowDataset(Dataset):
    """常驻内存的 PPG 滑窗 -> 标量心率（bpm）PyTorch Dataset，便于快速 GPU 训练。"""

    def __init__(
        self,
        windows: np.ndarray,
        targets: np.ndarray,
        record_ids: list[str],
        subject_ids: list[str],
        stats: WindowStats,
    ) -> None:
        # 增加通道维 (N, L) -> (N, 1, L)，匹配 PyTorch Conv1d 输入格式
        self.windows = torch.from_numpy(windows.astype(np.float32, copy=False)).unsqueeze(1)
        self.targets = torch.from_numpy(targets.astype(np.float32, copy=False))
        self.record_ids = record_ids
        self.subject_ids = subject_ids
        self.stats = stats

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.windows[idx], self.targets[idx]


def _extract_record_windows(
    raw_dir: Path,
    record_id: str,
    subject_id: str,
    window_sec: int,
    stride_sec: int,
    filter_ppg: bool,
) -> tuple[list[np.ndarray], list[float], list[str], list[str], int]:
    """从单条记录中提取对齐后的 PPG 滑窗与 HR 标签，并过滤 NaN、异常值与平线窗。"""
    # 1. 只读加载原始 CSV，剥离列名前后空格后按列名精确取值（防止列序变体踩坑）
    sig_df = pd.read_csv(raw_dir / f"{record_id}_Signals.csv")
    sig_df.columns = [c.strip() for c in sig_df.columns]
    num_df = pd.read_csv(raw_dir / f"{record_id}_Numerics.csv")
    num_df.columns = [c.strip() for c in num_df.columns]

    if "PLETH" not in sig_df.columns:
        raise ValueError(f"{record_id}_Signals.csv 缺少 PLETH 列")
    if "HR" not in num_df.columns:
        raise ValueError(f"{record_id}_Numerics.csv 缺少 HR 列")

    pleth = pd.to_numeric(sig_df["PLETH"], errors="coerce").to_numpy(dtype=np.float32)
    hr = pd.to_numeric(num_df["HR"], errors="coerce").to_numpy(dtype=np.float32)

    # 2. 若开启滤波开关，先对整条记录做 0.5–8.0 Hz 零相位带通滤波再切窗（避免窗口边界振铃）
    if filter_ppg and np.isfinite(pleth).all() and pleth.size > 32:
        pleth = bandpass_filter_ppg(pleth, fs_hz=SIGNALS_FS_HZ)

    # 3. 按时间秒对齐 125 Hz 波形与 1 Hz 心率，滑窗切片并过滤坏窗
    max_sec = min(pleth.size // SIGNALS_FS_HZ, hr.size)
    win_len = window_sec * SIGNALS_FS_HZ

    windows: list[np.ndarray] = []
    targets: list[float] = []
    rec_ids: list[str] = []
    subj_ids: list[str] = []
    skipped = 0

    for start_sec in range(0, max_sec - window_sec + 1, stride_sec):
        p_start = start_sec * SIGNALS_FS_HZ
        p_win = pleth[p_start : p_start + win_len]
        h_win = hr[start_sec : start_sec + window_sec]

        # 过滤长度不足、含 NaN/Inf、心率越界或传感器平线脱落的异常窗
        if p_win.size != win_len or h_win.size != window_sec:
            skipped += 1
            continue
        if not np.isfinite(p_win).all() or not np.isfinite(h_win).all():
            skipped += 1
            continue

        hr_mean = float(np.mean(h_win))
        if not (MIN_VALID_HR_BPM <= hr_mean <= MAX_VALID_HR_BPM):
            skipped += 1
            continue

        std = float(np.std(p_win))
        if std < MIN_PPG_STD:
            skipped += 1
            continue

        # 4. 窗口级 z-score 标准化，消除不同受试者之间 PPG 增益与基线幅值差异
        norm_win = (p_win - float(np.mean(p_win))) / (std + 1e-6)
        windows.append(norm_win.astype(np.float32, copy=False))
        targets.append(hr_mean)
        rec_ids.append(record_id)
        subj_ids.append(subject_id)

    return windows, targets, rec_ids, subj_ids, skipped


def _build_partition_dataset(
    split_name: str,
    raw_dir: Path,
    manifest: dict[str, Any],
    window_sec: int,
    stride_sec: int,
    filter_ppg: bool,
) -> PPGWindowDataset:
    """根据切分清单中指定分区（train/val/test）的记录列表，汇总构造 Dataset。"""
    block = manifest["splits"][split_name]
    records_meta = manifest["records_meta"]

    all_windows: list[np.ndarray] = []
    all_targets: list[float] = []
    all_rec_ids: list[str] = []
    all_subj_ids: list[str] = []
    total_skipped = 0

    # 逐条读取该分区名下的记录并拼接所有有效滑窗
    for rec_id in block["records"]:
        sid = records_meta[rec_id]["subject_id"]
        w, t, rids, sids, skipped = _extract_record_windows(
            raw_dir=raw_dir,
            record_id=rec_id,
            subject_id=sid,
            window_sec=window_sec,
            stride_sec=stride_sec,
            filter_ppg=filter_ppg,
        )
        all_windows.extend(w)
        all_targets.extend(t)
        all_rec_ids.extend(rids)
        all_subj_ids.extend(sids)
        total_skipped += skipped

    if not all_windows:
        raise ValueError(f"分区 '{split_name}' 未提取到任何有效滑窗样本")

    stats = WindowStats(
        split_name=split_name,
        num_records=len(block["records"]),
        num_subjects=len(block["subjects"]),
        num_windows=len(all_windows),
        skipped_windows=total_skipped,
    )
    return PPGWindowDataset(
        windows=np.stack(all_windows, axis=0),
        targets=np.asarray(all_targets, dtype=np.float32),
        record_ids=all_rec_ids,
        subject_ids=all_subj_ids,
        stats=stats,
    )


def load_train_val_datasets(
    raw_dir: Path,
    split_manifest_path: Path | None = None,
    window_sec: int = 8,
    stride_sec: int = 4,
    filter_ppg: bool = False,
) -> tuple[PPGWindowDataset, PPGWindowDataset]:
    """严格仅加载 `train` 与 `val` 分区（代码层面绝不触碰 `test`）。"""
    manifest = load_split_manifest(split_manifest_path)
    train_ds = _build_partition_dataset(
        "train", raw_dir, manifest, window_sec, stride_sec, filter_ppg
    )
    val_ds = _build_partition_dataset(
        "val", raw_dir, manifest, window_sec, stride_sec, filter_ppg
    )
    return train_ds, val_ds


def load_test_dataset(
    raw_dir: Path,
    split_manifest_path: Path | None = None,
    window_sec: int = 8,
    stride_sec: int = 4,
    filter_ppg: bool = False,
) -> PPGWindowDataset:
    """加载锁死的 `test` 分区（仅限 `worker/eval_test.py` 最终单次评估使用）。"""
    manifest = load_split_manifest(split_manifest_path)
    return _build_partition_dataset(
        "test", raw_dir, manifest, window_sec, stride_sec, filter_ppg
    )
