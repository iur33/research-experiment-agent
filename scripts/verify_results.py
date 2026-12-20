"""Recompute the reported comparisons using only bundled numeric summaries."""

import json
from itertools import combinations
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def verify():
    data = json.loads((ROOT / "eval/reports/scores.json").read_text(encoding="utf8"))
    pool = {(s, i): v for s, i, v in data["pool"]}
    assert len(pool) == 60 and len(data["search"]) == 30
    for name in ("grid", "random", "tpe", "rule", "mae", "full"):
        scores = [
            min(pool[s, i] for i in ids) for s, k, ids in data["search"] if k == name
        ]
        assert len(scores) == 5
        print("P0", name, round(mean(scores), 5))
    expected = mean(
        min(pool[s, i] for i in (0, *ids))
        for s in {s for s, _ in pool}
        for ids in combinations(range(1, 12), 4)
    )
    print("P0 random expectation", round(expected, 5))
    assert round(expected, 4) == 3.306
    for v in (1, 2):
        for case in (
            "normal",
            "lost_reply",
            "checkpoint",
            "no_checkpoint",
            "divergence",
        ):
            rows = [r for r in data["faults"] if r[:2] == [case, v]]
            assert len(rows) == 20 and not any(r[4] for r in rows)
            print(
                "V",
                v,
                case,
                "valid",
                sum(r[2] for r in rows),
                "duplicates",
                sum(r[3] for r in rows),
            )
    for mode in ("scalar", "active", "full", "rule"):
        hits = [ok for k, ok in data["diagnosis"] if k == mode]
        assert len(hits) == 30
        print("P1", mode, sum(hits), "/", len(hits))
    rows = data["p2"]
    matched = [r for r in rows if r[-2:] == [3, 3]]
    assert (len(rows), len(matched)) == (40, 23)
    for subset in (rows, matched):
        print(
            "P2",
            len(subset),
            "base greedy batch agent",
            [round(mean(col), 5) for col in list(zip(*subset))[:4]],
        )
    print("P2 tokens batch agent", [sum(r[i] for r in rows) for i in (4, 5)])
    for phase in ("results", "revised"):
        rows = data[phase]
        assert len({tuple(r[:3]) for r in rows}) == len(rows) == 144
        for mode in ("legacy", "rule", "fixed", "ledger", "code", "both"):
            vals = [r[4] for r in rows if r[2] == mode]
            assert len(vals) == 24
            print("P3", phase, mode, round(mean(vals), 5))
    traces = json.loads((ROOT / "examples/traces.json").read_text(encoding="utf8"))
    for key, item in traces.items():
        phase = "results" if item["first"] else "revised"
        assert [r[3:] for r in data[phase] if "_".join(map(str, r[:3])) == key] == [
            [item["before"], item["late"]]
        ]


if __name__ == "__main__":
    verify()
