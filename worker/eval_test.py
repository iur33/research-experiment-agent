"""锁死的独立测试集最终评估 CLI。

防泄漏契约：
本脚本严禁注册到 Agent 工具层（`exp_agent/harness/tools.py`），仅在模型选型与调参彻底
锁定后，由人工或最终评测流程单次执行，避免测试集泄漏。

用法：
    python worker/eval_test.py --run-id baseline_01
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exp_agent.config import load_config
from worker.dataset import load_test_dataset
from worker.model import PPGHeartRateCNN
from worker.train_ppg_hr import atomic_write_json, evaluate_dataset, resolve_device


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在锁死的 BIDMC test 集上单次评估已训练好的 Checkpoint。")
    parser.add_argument("--run-id", required=True, help="已完成训练的实验编号。")
    parser.add_argument("--checkpoint", choices=["best", "latest"], default="best", help="选用的 Checkpoint。")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="计算设备。")
    parser.add_argument("--raw-dir", type=Path, default=None, help="覆盖原始数据目录（测试用）。")
    parser.add_argument("--split-file", type=Path, default=None, help="覆盖切分清单路径（测试用）。")
    parser.add_argument("--run-dir", type=Path, default=None, help="覆盖实验目录（测试用）。")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # 1. 定位实验配置与指定 Checkpoint，缺失则显式报错
    args = parse_args(argv)
    cfg = load_config()
    run_dir = args.run_dir or (cfg.experiments_dir / args.run_id)
    config_path = run_dir / "config.json"
    ckpt_path = run_dir / "checkpoints" / f"{args.checkpoint}.pt"

    if not config_path.exists():
        raise FileNotFoundError(f"实验目录 {run_dir} 下缺少 config.json")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"缺少 Checkpoint 文件：{ckpt_path}")

    # 2. 按训练时相同的滑窗/滤波配方加载锁死的 test 分区
    run_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    raw_dir = args.raw_dir or Path(run_cfg["raw_dir"])
    split_file = args.split_file or Path(run_cfg["split_file"])
    device = resolve_device(args.device)

    test_ds = load_test_dataset(
        raw_dir=raw_dir,
        split_manifest_path=split_file,
        window_sec=int(run_cfg["window_sec"]),
        stride_sec=int(run_cfg["stride_sec"]),
        filter_ppg=bool(run_cfg["filter_ppg"]),
    )

    # 3. 重建模型、载入权重并在 test 集上做单次推理评估
    model = PPGHeartRateCNN(
        hidden_channels=int(run_cfg["hidden_channels"]),
        dropout=float(run_cfg["dropout"]),
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    test_mae, test_rmse, subject_rows = evaluate_dataset(
        model, test_ds, device, int(run_cfg["batch_size"])
    )

    # 4. 原子写入独立测试成绩单 test_metrics.json
    payload = {
        "run_id": args.run_id,
        "split_evaluated": "test",
        "checkpoint_used": ckpt_path.name,
        "checkpoint_epoch": int(ckpt["epoch"]),
        "test_mae": round(test_mae, 4),
        "test_rmse": round(test_rmse, 4),
        "test_stats": test_ds.stats.to_dict(),
        "subjects": subject_rows,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_path = run_dir / "test_metrics.json"
    atomic_write_json(out_path, payload)

    print(
        f"测试集最终评估完成 | run_id={args.run_id} ({ckpt_path.name}, epoch={ckpt['epoch']}) | "
        f"test_mae={test_mae:.4f} test_rmse={test_rmse:.4f} -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
