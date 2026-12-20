"""同预算对照。每个策略独立运行，固定首组、训练轮数与种子。"""

import argparse
import json
import time
from pathlib import Path

import optuna

from exp_agent.cli import main
from exp_agent.config import load_config
from exp_agent.harness.schemas import validate_safe_run_id
from exp_agent.harness.tools import build_default_tool_registry

SPACE = {
    "lr": [0.0005, 0.001, 0.002],
    "filter_ppg": [False, True],
    "dropout": [0.1, 0.3],
}
GOAL = """完成恰好5次独立实验。每次固定 epochs=10, seed=42，其余默认，
只能调整 lr ∈ [0.0005,0.001,0.002]（三选一）、filter_ppg 布尔值、dropout 二选一 0.1 或 0.3。
第一次用默认值，后续根据验证反馈逐次选不同组合。禁止续训，省略 run_id。简洁报告。"""


def search(prefix, strategy):
    cfg = load_config()
    cfg.ensure_runtime_dirs()
    sid = f"{prefix}_{strategy}"
    start = time.monotonic()
    # 1. 固定对照的起点，拒绝覆盖旧实验。
    if list(cfg.experiments_dir.glob(sid + "_exp*")):
        raise ValueError("请换一个新的前缀")
    if strategy == "agent":
        if main(
            [
                "run",
                "--session-id",
                sid,
                "--goal",
                GOAL,
                "--max-experiments",
                "5",
                "--max-steps",
                "20",
                "--quiet",
            ]
        ):
            raise RuntimeError("Agent 未正常完成")
    else:
        registry, _ = build_default_tool_registry(cfg, 5, sid)
        study = optuna.create_study(
            sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=2)
        )
        study.enqueue_trial({"lr": 0.001, "filter_ppg": False, "dropout": 0.1})

        def objective(trial):
            args = {k: trial.suggest_categorical(k, v) for k, v in SPACE.items()}
            result = registry.dispatch("start_experiment", args)
            if not result.ok:
                raise RuntimeError(result.error)
            return result.data["best_val_mae"]

        study.optimize(objective, n_trials=5)
    # 2. 对照实际落盘的配置，失败时不补抽。
    rows = []
    for path in sorted(cfg.experiments_dir.glob(sid + "_exp*/metrics.json")):
        m = json.loads(path.read_text("utf-8"))
        c = json.loads(path.with_name("config.json").read_text("utf-8"))
        assert m["split_evaluated"] == "val" and m["status"] == "succeeded"
        assert all(c[k] in v for k, v in SPACE.items())
        assert all(
            c[k] == v
            for k, v in {
                "epochs": 10,
                "seed": 42,
                "batch_size": 64,
                "hidden_channels": 32,
                "weight_decay": 0.0001,
                "window_sec": 8,
                "stride_sec": 4,
            }.items()
        )
        if not rows:
            assert c["lr"] == 0.001 and not c["filter_ppg"] and c["dropout"] == 0.1
        rows.append(
            {
                **{k: c[k] for k in SPACE},
                **{
                    k: m[k]
                    for k in ("run_id", "best_val_mae", "best_epoch", "best_val_rmse")
                },
            }
        )
    assert len(rows) == 5
    Path(cfg.exports_dir, sid + ".json").write_text(
        json.dumps(
            {"seconds": round(time.monotonic() - start, 2), "rows": rows}, indent=2
        ),
        "utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix", type=validate_safe_run_id)
    parser.add_argument("strategy", choices=["optuna", "agent"])
    args = parser.parse_args()
    search(args.prefix, args.strategy)
