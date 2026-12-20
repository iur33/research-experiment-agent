"""独立 PPG 心率估计训练 CLI（严格仅使用 train / val 分区）。

每次运行会在 `<output_dir>`（默认 `runs/experiments/<run_id>/`）产出 5 类标准化文件：
1. `config.json`          - 超参、切分清单、样本统计与设备信息
2. `metrics.json`         - 逐 epoch 训练/验证历史、最佳 MAE/RMSE、运行状态与耗时
3. `subject_errors.json`  - 验证集分受试者误差明细（按 MAE 从高到低排序）
4. `train.log`            - 带时间戳的训练日志（`--resume` 续训时自动追加）
5. `checkpoints/latest.pt` 与 `checkpoints/best.pt` - 可断点续训的 PyTorch Checkpoint

用法：
    python worker/train_ppg_hr.py --run-id baseline_01 --epochs 15 --lr 1e-3
    python worker/train_ppg_hr.py --run-id baseline_01 --epochs 25 --resume
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exp_agent.config import load_config
from worker.dataset import PPGWindowDataset, load_train_val_datasets
from worker.model import PPGHeartRateCNN


def seed_everything(seed: int) -> None:
    """固定 Python / NumPy / PyTorch 随机种子，提升实验可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    """解析运行设备（`auto` 优先使用 CUDA GPU）。"""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def atomic_write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    """通过临时文件 + `os.replace` 原子写入 JSON，避免进程中途被强杀时留下损坏的半截文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(tmp_path, path)


def atomic_save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """原子保存 PyTorch Checkpoint，防止中断写坏 `latest.pt` 或 `best.pt`。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def current_git_commit(root: Path) -> str:
    """获取当前仓库短 commit 哈希，便于追踪实验对应的代码版本。"""
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root),
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except OSError:
        return "unknown"


def evaluate_dataset(
    model: nn.Module,
    dataset: PPGWindowDataset,
    device: torch.device,
    batch_size: int,
) -> tuple[float, float, list[dict[str, Any]]]:
    """在指定数据集上计算整体 MAE / RMSE 以及按受试者聚合的误差明细。"""
    # 1. 无梯度前向推理，收集全部分区样本的预测值与真实标签
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds_chunks: list[np.ndarray] = []
    targets_chunks: list[np.ndarray] = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pred = model(x).cpu().numpy()
            preds_chunks.append(pred)
            targets_chunks.append(y.numpy())

    preds = np.concatenate(preds_chunks, axis=0)
    targets = np.concatenate(targets_chunks, axis=0)

    if not np.isfinite(preds).all():
        return float("nan"), float("nan"), []

    # 2. 计算整体 MAE 与 RMSE
    errors = preds - targets
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))

    # 3. 按 (subject_id, record_id) 分组汇总个体误差，按 MAE 降序排好供 Agent 诊断最差病人
    grouped: dict[tuple[str, str], list[int]] = {}
    for idx, (sid, rid) in enumerate(zip(dataset.subject_ids, dataset.record_ids)):
        grouped.setdefault((sid, rid), []).append(idx)

    subject_rows: list[dict[str, Any]] = []
    for (sid, rid), indices in grouped.items():
        p_sub = preds[indices]
        t_sub = targets[indices]
        e_sub = p_sub - t_sub
        subject_rows.append(
            {
                "subject_id": sid,
                "record_id": rid,
                "num_windows": len(indices),
                "mae": round(float(np.mean(np.abs(e_sub))), 4),
                "rmse": round(float(np.sqrt(np.mean(e_sub**2))), 4),
                "mean_true_hr": round(float(np.mean(t_sub)), 2),
                "mean_pred_hr": round(float(np.mean(p_sub)), 2),
                "bias": round(float(np.mean(e_sub)), 4),
            }
        )
    subject_rows.sort(key=lambda row: row["mae"], reverse=True)
    return mae, rmse, subject_rows


class RunLogger:
    """同时输出到标准输出并追加写入 `train.log` 的轻量日志器。"""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, message: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        line = f"[{ts}] {message}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在 BIDMC（仅 train/val）上训练轻量 1D-CNN 心率模型。")
    parser.add_argument("--run-id", required=True, help="逻辑实验编号（决定产物目录名）。")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率。")
    parser.add_argument("--epochs", type=int, default=15, help="目标总训练轮数。")
    parser.add_argument("--batch-size", type=int, default=64, help="批大小。")
    parser.add_argument("--hidden-channels", type=int, default=32, help="首层卷积通道数。")
    parser.add_argument("--dropout", type=float, default=0.1, help="全连接头 Dropout 比例。")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW 权重衰减。")
    parser.add_argument("--window-sec", type=int, default=8, help="PPG 滑窗长度（秒）。")
    parser.add_argument("--stride-sec", type=int, default=4, help="PPG 滑窗步长（秒）。")
    parser.add_argument(
        "--filter-ppg",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="是否对 PPG 波形启用 0.5–8.0 Hz Butterworth 带通滤波。",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子。")
    parser.add_argument("--checkpoint-every", type=int, default=5, help="每隔多少 epoch 保存一次 latest.pt。")
    parser.add_argument("--resume", action="store_true", help="从 checkpoints/latest.pt 断点续训。")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="计算设备。")
    parser.add_argument("--raw-dir", type=Path, default=None, help="覆盖原始 BIDMC 目录（测试用）。")
    parser.add_argument("--split-file", type=Path, default=None, help="覆盖切分清单路径（测试用）。")
    parser.add_argument("--output-dir", type=Path, default=None, help="覆盖产物输出目录（测试用）。")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # 1. 参数校验与实验输出目录初始化
    args = parse_args(argv)
    if args.epochs < 1:
        raise ValueError("--epochs 必须大于等于 1")
    if args.checkpoint_every < 1:
        raise ValueError("--checkpoint-every 必须大于等于 1")

    cfg = load_config()
    raw_dir = args.raw_dir or cfg.data_raw_dir
    split_file = args.split_file or (cfg.data_splits_dir / "split_v1.json")
    run_dir = args.output_dir or (cfg.experiments_dir / args.run_id)
    ckpt_dir = run_dir / "checkpoints"
    latest_ckpt_path = ckpt_dir / "latest.pt"
    best_ckpt_path = ckpt_dir / "best.pt"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger = RunLogger(run_dir / "train.log")
    t0 = time.perf_counter()

    seed_everything(args.seed)
    device = resolve_device(args.device)

    # 2. 仅加载 train / val 数据集，并初始化模型、优化器与 SmoothL1 损失函数
    train_ds, val_ds = load_train_val_datasets(
        raw_dir=raw_dir,
        split_manifest_path=split_file,
        window_sec=args.window_sec,
        stride_sec=args.stride_sec,
        filter_ppg=args.filter_ppg,
    )

    model = PPGHeartRateCNN(
        hidden_channels=args.hidden_channels,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    criterion = nn.SmoothL1Loss(beta=2.0)

    # 3. 立即落盘实验身份证 config.json（即使后续中断也能查清本次配方）
    config_payload: dict[str, Any] = {
        "run_id": args.run_id,
        "model_class": "PPGHeartRateCNN",
        "lr": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hidden_channels": args.hidden_channels,
        "dropout": args.dropout,
        "weight_decay": args.weight_decay,
        "window_sec": args.window_sec,
        "stride_sec": args.stride_sec,
        "filter_ppg": args.filter_ppg,
        "seed": args.seed,
        "checkpoint_every": args.checkpoint_every,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "split_file": str(split_file),
        "raw_dir": str(raw_dir),
        "git_commit": current_git_commit(cfg.project_root),
        "train_stats": train_ds.stats.to_dict(),
        "val_stats": val_ds.stats.to_dict(),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(run_dir / "config.json", config_payload)

    # 4. 断点续训检查：若传入 --resume 且存在 latest.pt，则恢复权重、优化器状态与历史曲线
    start_epoch = 1
    resumed_from_epoch: int | None = None
    best_val_mae = float("inf")
    best_val_rmse = float("inf")
    best_epoch = 0
    history: list[dict[str, Any]] = []

    if args.resume and latest_ckpt_path.exists():
        ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        resumed_from_epoch = int(ckpt["epoch"])
        start_epoch = resumed_from_epoch + 1
        best_val_mae = float(ckpt.get("best_val_mae", float("inf")))
        best_val_rmse = float(ckpt.get("best_val_rmse", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", 0))
        history = list(ckpt.get("history", []))
        logger.log(
            f"从断点恢复 | run_id={args.run_id} | 来源={latest_ckpt_path.name} "
            f"(已完成 epoch={resumed_from_epoch} -> 目标 epochs={args.epochs}, "
            f"当前最佳 val_mae={best_val_mae:.4f})"
        )
    else:
        logger.log(
            f"开始训练 | run_id={args.run_id} | device={device} | "
            f"lr={args.lr} epochs={args.epochs} batch_size={args.batch_size} "
            f"hidden={args.hidden_channels} dropout={args.dropout} "
            f"weight_decay={args.weight_decay} filter_ppg={args.filter_ppg} | "
            f"训练窗={len(train_ds)} 验证窗={len(val_ds)}"
        )

    diverged = False
    divergence_reason: str | None = None
    last_val_mae = history[-1]["val_mae"] if history else float("nan")
    last_val_rmse = history[-1]["val_rmse"] if history else float("nan")
    latest_subject_errors: list[dict[str, Any]] = []

    # 5. 主训练循环：逐 epoch 训练、验证集打分、检测 NaN 发散并原子保存 Checkpoint
    if start_epoch > args.epochs:
        logger.log(
            f"提示：当前已完成 epoch={resumed_from_epoch} >= 目标 epochs={args.epochs}，跳过额外训练，直接复核验证集指标。"
        )
        last_val_mae, last_val_rmse, latest_subject_errors = evaluate_dataset(
            model, val_ds, device, args.batch_size
        )
    else:
        gen = torch.Generator()
        gen.manual_seed(args.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            generator=gen,
        )

        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            running_loss = 0.0
            running_abs_err = 0.0
            seen = 0

            # 5.1 单轮小批量前向传播、反向传播与参数更新
            for x, y in train_loader:
                x = x.to(device)
                y = y.to(device)
                optimizer.zero_grad(set_to_none=True)
                pred = model(x)
                loss = criterion(pred, y)
                if not torch.isfinite(loss):
                    diverged = True
                    divergence_reason = f"第 {epoch} 轮训练 loss 出现 NaN/Inf（梯度发散）"
                    break
                loss.backward()
                optimizer.step()

                bs = int(y.shape[0])
                running_loss += float(loss.item()) * bs
                running_abs_err += float(torch.abs(pred.detach() - y).sum().item())
                seen += bs

            if diverged:
                logger.log(f"错误：{divergence_reason}")
                break

            # 5.2 在验证集上评估当前 epoch 表现
            train_loss = running_loss / max(1, seen)
            train_mae = running_abs_err / max(1, seen)
            val_mae, val_rmse, subject_rows = evaluate_dataset(
                model, val_ds, device, args.batch_size
            )
            if not math.isfinite(val_mae) or not math.isfinite(val_rmse):
                diverged = True
                divergence_reason = f"第 {epoch} 轮验证指标出现 NaN/Inf"
                logger.log(f"错误：{divergence_reason}")
                break

            last_val_mae = val_mae
            last_val_rmse = val_rmse
            latest_subject_errors = subject_rows

            epoch_entry = {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_mae": round(train_mae, 4),
                "val_mae": round(val_mae, 4),
                "val_rmse": round(val_rmse, 4),
            }
            history.append(epoch_entry)

            # 5.3 刷新最佳成绩并按策略原子写入 best.pt / latest.pt
            improved = val_mae < best_val_mae
            if improved:
                best_val_mae = val_mae
                best_val_rmse = val_rmse
                best_epoch = epoch

            ckpt_payload = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_mae": best_val_mae,
                "best_val_rmse": best_val_rmse,
                "best_epoch": best_epoch,
                "history": history,
                "config": config_payload,
            }
            if improved:
                atomic_save_checkpoint(best_ckpt_path, ckpt_payload)
            if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
                atomic_save_checkpoint(latest_ckpt_path, ckpt_payload)

            marker = " *最佳*" if improved else ""
            logger.log(
                f"Epoch {epoch:02d}/{args.epochs:02d} | "
                f"train_loss={train_loss:.4f} train_mae={train_mae:.4f} | "
                f"val_mae={val_mae:.4f} val_rmse={val_rmse:.4f}{marker}"
            )

    # 6. 收尾：基于 best.pt 复算分受试者误差，并原子落盘 metrics.json 与 subject_errors.json
    if not diverged and best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        _, _, latest_subject_errors = evaluate_dataset(model, val_ds, device, args.batch_size)

    elapsed_sec = round(time.perf_counter() - t0, 3)
    epochs_completed = history[-1]["epoch"] if history else 0
    status = "failed_diverged" if diverged else "succeeded"

    metrics_payload: dict[str, Any] = {
        "run_id": args.run_id,
        "status": status,
        "diverged": diverged,
        "divergence_reason": divergence_reason,
        "split_evaluated": "val",
        "epochs_completed": epochs_completed,
        "target_epochs": args.epochs,
        "resumed_from_epoch": resumed_from_epoch,
        "best_epoch": best_epoch if best_epoch > 0 else None,
        "best_val_mae": round(best_val_mae, 4) if math.isfinite(best_val_mae) else None,
        "best_val_rmse": round(best_val_rmse, 4) if math.isfinite(best_val_rmse) else None,
        "final_val_mae": round(last_val_mae, 4) if math.isfinite(last_val_mae) else None,
        "final_val_rmse": round(last_val_rmse, 4) if math.isfinite(last_val_rmse) else None,
        "elapsed_sec": elapsed_sec,
        "history": history,
    }
    atomic_write_json(run_dir / "metrics.json", metrics_payload)
    atomic_write_json(
        run_dir / "subject_errors.json",
        {
            "run_id": args.run_id,
            "split": "val",
            "checkpoint": "best.pt" if best_ckpt_path.exists() else "latest",
            "subjects": latest_subject_errors,
        },
    )

    logger.log(
        f"训练结束 | run_id={args.run_id} | status={status} | "
        f"最佳 val_mae={metrics_payload['best_val_mae']} (epoch={best_epoch}) | "
        f"耗时={elapsed_sec:.2f}s"
    )
    # 若发散返回退出码 2，便于 S3 Runtime 准确识别为训练失败并交由 Agent 读日志诊断
    return 2 if diverged else 0


if __name__ == "__main__":
    raise SystemExit(main())
