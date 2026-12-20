"""Post-hoc rule ablation. No LLM calls or training."""

from .common import read
from .diagnose import rule
from .reference import ROOT, SEEDS


def curve_first(obs):
    rows = obs["training"]["train_val"]
    if rows[-1][1] > rows[0][1] and rows[-1][0] < rows[0][0]:
        return "rollback"
    return rule(obs)


if __name__ == "__main__":
    for policy in (rule, curve_first):
        cases = [obs for seed in SEEDS for obs in read(ROOT / f"{seed}.json").values()]
        extra = [
            read(ROOT.parent / "overfit" / f"{seed}.json")["obs"] for seed in SEEDS
        ]
        print(
            policy.__name__,
            sum(policy(o) == o["target"] for o in cases),
            sum(policy(o) == "rollback" for o in extra),
        )
