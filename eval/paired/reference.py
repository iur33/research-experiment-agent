"""New seeds, paired full context with and without a prior healthy observation."""

import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from exp_agent.config import load_config
from worker.dataset import load_train_val_datasets

from . import common, diagnose, intervene, pool

ROOT = Path("runs/reference")
SEEDS = [83, 97, 109, 127, 139]


def run(item):
    seed, case, mode = item
    path = ROOT / f"{seed}_{case}_{mode}.json"
    if path.exists():
        return
    data = common.read(ROOT / f"{seed}.json")
    obs = data[case]
    visible = {k: obs[k] for k in ("summary", "training", "signal")}
    if mode == "reference":
        visible["summary"] = dict(
            visible["summary"],
            healthy_reference={k: data["clean"][k] for k in ("training", "signal")},
        )
    result = diagnose.decide(visible, "rule" if mode == "rule" else "full")
    common.save(
        path,
        dict(
            result,
            correct=result["action"] == obs["target"],
            seed=seed,
            case=case,
            mode=mode,
        ),
    )


def main():
    common.ROOT = pool.ROOT = intervene.ROOT = ROOT
    intervene.SEEDS = SEEDS
    torch.set_num_threads(2)
    ROOT.mkdir(parents=True, exist_ok=True)
    t, v = load_train_val_datasets(load_config().data_raw_dir)
    groups = [
        torch.tensor([u == s for u in v.subject_ids], device="cuda")
        for s in sorted(set(v.subject_ids))
    ]
    tasks = []
    for seed in SEEDS:
        path = ROOT / f"{seed}.json"
        if not path.exists():
            if not common.cell(seed, 0).exists():
                ds = (
                    t.windows.cuda(),
                    t.targets.cuda(),
                    v.windows.cuda(),
                    v.targets.cuda(),
                    groups,
                )
                common.save(common.cell(seed, 0), pool.train(seed, 0, ds))
            common.save(path, intervene.cases(seed, t, v))
        tasks.extend(
            (seed, c, m)
            for c in common.read(path)
            for m in ("full", "reference", "rule")
        )
        print(seed, flush=True)
    random.Random(83).shuffle(tasks)
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(run, tasks))


if __name__ == "__main__":
    main()
