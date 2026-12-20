"""Recompute P2 results using only saved observations and approved probes."""

from collections import Counter
from statistics import mean, median

from .challenge import BASE, CASES, ROOT, SEEDS, choose, key, policies
from .common import read, save


def summarize():
    rows = []
    for seed in SEEDS:
        for case in CASES:
            f = f"{seed}_{case}.json"
            data = read(ROOT / "pool" / f)
            cells = data["cells"]
            obs = {k: v["obs"] for k, v in cells.items()}
            sc = read(ROOT / "scores" / f)
            batch = read(ROOT / "batch" / f) if (ROOT / "batch" / f).exists() else None
            agent = sc["agent"]
            extra = read(ROOT / "confirmation" / f)["cells"]
            old, initial, greedy = policies(data["meta"], obs)
            assert old == sc["old"] and len(cells) == 48
            choices = {
                "base": BASE,
                "old": initial,
                "greedy": choose(obs, greedy),
                "one": choose(obs, agent["actions"][:1]),
                "agent": choose(obs, agent["actions"]),
            }
            if batch:
                choices["batch"] = choose(obs, batch["actions"])
            for mode, a in choices.items():
                assert list(a) == (
                    sc["choices"][mode] if mode != "batch" else batch["choice"]
                )
            late = {k: cells[key(a)]["late"] for k, a in choices.items()}
            assert not batch or batch["late"] == late["batch"]
            assert all(late[k] == v for k, v in sc["late"].items())
            swap = policies(data["meta"], obs, (20, 14))[2]
            late["swapped"] = cells[key(choose(obs, swap))]["late"]
            empty = extra[key(BASE)]
            tail = {}
            for k, a in choices.items():
                trial = extra[key(a)]
                tail[k] = trial["tail"]
                tail[k + "_checked"] = (
                    trial if empty["check"] - trial["check"] >= 0.15 else empty
                )["tail"]
            rows.append(
                {
                    "seed": seed,
                    "case": case,
                    "late": late,
                    "tail": tail,
                    "choices": choices,
                    "agent": agent,
                    "batch": batch,
                }
            )

    def metrics(group, field="late", modes=("base", "old", "greedy", "one", "agent")):
        if not group:
            return {}

        def column(k):
            return [x[field][k] for x in group]

        def wins(k, j):
            ds = [a - b for a, b in zip(column(k), column(j))]
            return [
                sum(d <= -0.15 for d in ds),
                sum(abs(d) < 0.15 for d in ds),
                sum(d >= 0.15 for d in ds),
            ]

        return {
            k: {
                "mae": round(mean(column(k)), 5),
                "base": wins(k, "base"),
                "vs_agent": wins("agent", k) if "agent" in modes else None,
            }
            for k in modes
        }

    complete = [x for x in rows if len(x["agent"]["actions"]) == 3]
    matched = [x for x in complete if x["batch"] and len(x["batch"]["actions"]) == 3]
    rules = ("base", "old", "greedy")
    tail = ("base", "old", "old_checked", "greedy", "greedy_checked")
    report = {
        "n": len(complete),
        "m": len(matched),
        "all_rules": metrics(rows, modes=rules),
        "tail": metrics(rows, "tail", tail),
        "paired_tail": metrics(complete, "tail", (*tail, "agent", "agent_checked")),
        "transient_tail": metrics(
            [x for x in rows if x["case"] == "transient"], "tail", tail
        ),
        "overall": metrics(complete),
        "matched": metrics(matched, modes=(*rules, "batch", "agent")),
        "combined": metrics([x for x in complete if x["case"] in CASES[5:]]),
        "cases": {c: metrics([x for x in complete if x["case"] == c]) for c in CASES},
        "counts": {c: sum(x["case"] == c for x in complete) for c in CASES},
        "status": dict(Counter(x["agent"]["status"] for x in rows)),
        "serial": sum(max(x["agent"]["calls"], default=0) == 1 for x in complete),
    }
    for k, group in (
        ("agent", complete),
        ("batch", matched),
        ("paired_agent", matched),
    ):
        mode = "agent" if k == "paired_agent" else k
        if group:
            report[k] = {
                "tokens": sum(x[mode]["tokens"] for x in group),
                "probes": sum(len(x[mode]["actions"]) for x in group),
                "median": round(median(x[mode]["seconds"] for x in group), 2),
                "clean_actions": sum(
                    tuple(x["choices"][mode]) != BASE
                    for x in group
                    if x["case"] == "clean"
                ),
            }
    if all(x["batch"] for x in rows):
        modes = (*rules, "batch", "one", "agent", "swapped")
        report["all"] = metrics(rows, modes=modes)
        report["all_tail"] = metrics(
            rows, "tail", (*tail, "batch", "batch_checked", "agent", "agent_checked")
        )
        report["all_combined"] = metrics(
            [x for x in rows if x["case"] in CASES[5:]], modes=modes
        )
        report["all_cases"] = {
            c: metrics([x for x in rows if x["case"] == c], modes=modes) for c in CASES
        }
        report["all_seeds"] = {
            s: metrics([x for x in rows if x["seed"] == s], modes=modes) for s in SEEDS
        }
        for k in ["batch", "agent"]:
            report["all_" + k] = {
                "tokens": sum(x[k]["tokens"] for x in rows),
                "probes": sum(len(x[k]["actions"]) for x in rows),
                "median": round(median(x[k]["seconds"] for x in rows), 2),
                "clean_actions": sum(
                    tuple(x["choices"][k]) != BASE for x in rows if x["case"] == "clean"
                ),
            }
    save(ROOT / "summary.json", report)
    print(report["n"], report["m"], report["status"])


if __name__ == "__main__":
    summarize()
