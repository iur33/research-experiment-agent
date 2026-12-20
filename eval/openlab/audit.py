"""Replay saved decisions with fresh networks, without sending any API requests."""

from collections import Counter
from statistics import mean, median

import numpy as np
import torch

from eval.paired.common import read, save

from .data import BASE, CASES, ROOT, SEEDS, Lab
from .numeric import execute
from .study import MODES, choose


def avg(seq):
    return round(mean(seq), 5)


def norm(a):
    return a[0], a[1], tuple(a[2])


def changes(values):
    return [
        sum(x <= -0.15 for x in values),
        sum(abs(x) < 0.15 for x in values),
        sum(x >= 0.15 for x in values),
    ]


def summarize(folder, labs, arrays):
    modes = MODES + ["legacy", "rule"]
    R = {m: [] for m in modes}
    details = []
    for pair, lab in labs.items():
        seed, case = pair
        cases = {}
        for m in modes:
            r = read(ROOT / folder / f"{seed}_{case}_{m}.json")
            acts = [norm(x) for x in r["actions"]]
            assert len(acts) == len(set(acts)) <= 3 and BASE not in acts
            choice = choose(lab, acts)
            assert choice == norm(r["chosen"])
            assert abs(lab.score(choice) - r["late"]) < 0.0002
            assert abs(lab.score(BASE) - r["before"]) < 0.0002
            r["first"] = lab.score(choose(lab, acts[:1]))
            c = r["context"]
            if m in ["code", "both"]:
                prog = (c["diagnosis"] or {}).get("code")
                result = c["diagnostic"]
                reason = "no program" if not prog else "invalid"
                if isinstance(result, list):
                    assert np.allclose(result, execute(prog, arrays[pair]), atol=0.0001)
                    reason = "unchanged"
                    for alt in arrays.values():
                        swapped = {
                            **arrays[pair],
                            **{k: alt[k] for k in ["P", "A", "B", "C"]},
                        }
                        try:
                            other = execute(prog, swapped)
                        except (
                            ValueError,
                            TypeError,
                            KeyError,
                            ArithmeticError,
                            IndexError,
                        ):
                            continue
                        if len(other) != len(result) or not np.allclose(
                            other, result, atol=1e-5
                        ):
                            reason = "responsive"
                            break
                r["check"] = reason
                details.append([seed, case, m, reason])
            R[m].append(r)
            cases[m] = acts
        k = min(len(cases[m]) for m in MODES)
        for m in modes:
            R[m][-1]["prefix"] = lab.score(choose(lab, cases[m][:k]))
            R[m][-1]["k"] = k
    out = {
        "before": avg(x["before"] for x in R["rule"]),
        "codes": details,
        "budget": dict(Counter(x["k"] for x in R["rule"])),
    }
    for m, rows in R.items():
        history = [e for x in rows for e in x["context"].get("history", [])]
        ledger = [e["ledger"] for e in history if "ledger" in e]
        out[m] = {
            "mae": avg(x["late"] for x in rows),
            "first": avg(x["first"] for x in rows),
            "prefix": avg(x["prefix"] for x in rows),
            "changes": changes([x["late"] - x["before"] for x in rows]),
            "vs_rule": changes(
                [x["late"] - b["late"] for x, b in zip(rows, R["rule"])]
            ),
            "vs_fixed": changes(
                [x["late"] - b["late"] for x, b in zip(rows, R["fixed"])]
            ),
            "valid": sum(len(x["actions"]) for x in rows),
            "missing": sum(e["proposal"] is None for e in history),
            "accepted_hypotheses": sum(e["supported"] for e in ledger),
            "overoptimistic": sum(
                e["predicted"] >= 0.15 and not e["supported"] for e in ledger
            ),
            "tokens": sum(x["tokens"] for x in rows),
            "seconds": round(median(x["seconds"] for x in rows), 2),
            "checks": dict(Counter(x.get("check") for x in rows if "check" in x)),
            "normal_interventions": sum(
                norm(x["chosen"]) != BASE for x in rows if x["case"] == "normal"
            ),
            "cases": {c: avg(x["late"] for x in rows if x["case"] == c) for c in CASES},
            "seeds": {
                seed: avg(x["late"] for x in rows if x["seed"] == seed)
                for seed in SEEDS
            },
        }
    out["case_base"] = {
        c: avg(x["before"] for x in R["rule"] if x["case"] == c) for c in CASES
    }
    for field in ("late", "prefix"):
        vals = np.array([[x[field] for x in R[m]] for m in MODES])
        f, h, c, b = vals
        out[field + "_effects"] = {
            n: avg(v.tolist())
            for n, v in [
                ("ledger", (h - f + b - c) / 2),
                ("code", (c - f + b - h) / 2),
                ("interaction", b - c - h + f),
            ]
        }
    save(ROOT / (folder + "_audit.json"), out)
    print(
        folder,
        out["before"],
        [out[m]["mae"] for m in modes],
        out["late_effects"],
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    labs = {(s, c): Lab(s, c) for s in SEEDS for c in CASES}
    arrays = {k: v.arrays() for k, v in labs.items()}
    for folder in ["results", "revised"]:
        summarize(folder, labs, arrays)
