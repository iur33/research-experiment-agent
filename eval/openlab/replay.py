"""Offline trace walkthrough, standard library only."""

import argparse
import json
from pathlib import Path


def show(seed, case, mode, folder):
    path = Path("runs/openlab") / folder / f"{seed}_{case}_{mode}.json"
    r = json.loads(path.read_text(encoding="utf8"))
    info = r["context"]
    print("前段起点", info["original"])
    print("标准概览", info.get("overview"))
    print("诊断请求", info.get("diagnosis"))
    print("诊断输出", info["diagnostic"])
    for n, e in enumerate(info.get("history", []), 1):
        print("第", n, "轮", e["proposal"])
        print("反馈", e.get("feedback", e.get("error")))
        if "ledger" in e:
            print("假设记录", e["ledger"])
    print("锁定动作", r["chosen"], "后段MAE", r["before"], "->", r["late"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int, choices=[151, 163, 179])
    p.add_argument(
        "case",
        choices=[
            "normal",
            "flip",
            "tone",
            "broad",
            "stack",
            "stale",
            "double",
            "temporary",
        ],
    )
    p.add_argument(
        "mode", choices=["fixed", "ledger", "code", "both", "legacy", "rule"]
    )
    p.add_argument("--first", action="store_true")
    p.add_argument(
        "--local", action="store_true", help="Read your own full local trace"
    )
    args = p.parse_args()
    if not args.local:
        samples = Path(__file__).resolve().parents[2] / "examples" / "traces.json"
        key = f"{args.seed}_{args.case}_{args.mode}"
        row = json.loads(samples.read_text(encoding="utf8")).get(key)
        if not row or args.first != row["first"]:
            p.error("No bundled example for this round. See README or use --local.")
        print("Redacted replay | flip, frequency (Hz), group count, early MAE")
        for i, step in enumerate(row["steps"], 1):
            print(i, step if step is not None else "No accepted probe")
        print("Selected (group IDs omitted)", row["chosen"])
        print("Late MAE (bpm)", row["before"], "->", row["late"])
        raise SystemExit(0)
    show(args.seed, args.case, args.mode, "results" if args.first else "revised")
