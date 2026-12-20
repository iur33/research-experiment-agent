"""Check whether fitting a fixed high-rate subset actually hurts validation."""

from pathlib import Path

import torch

from exp_agent.config import load_config
from worker.dataset import load_train_val_datasets
from worker.model import PPGHeartRateCNN
from worker.train_ppg_hr import seed_everything

from . import common, diagnose, intervene, reference


def main():
    torch.set_num_threads(2)
    t, v = load_train_val_datasets(load_config().data_raw_dir)
    ids = t.targets.topk(64).indices
    x, y = t.windows[ids].cuda(), t.targets[ids].numpy()
    groups = [
        [i for i, u in enumerate(v.subject_ids) if u == s]
        for s in sorted(set(v.subject_ids))
    ]
    early = [i for g in groups for i in g[:59]]
    late = [i for g in groups for i in g[60:]]
    for seed in reference.SEEDS:
        dest = Path(f"runs/overfit/{seed}.json")
        if dest.exists():
            continue
        seed_everything(seed)
        net = PPGHeartRateCNN().cuda()
        root = reference.ROOT
        net.load_state_dict(torch.load(root / f"base{seed}.pt", weights_only=True))
        net.eval()
        opt = torch.optim.AdamW(net.parameters(), lr=0.0002)
        curve = []
        for step in range(101):
            if step % 25 == 0:
                err = intervene.estimate(net, v.windows.cuda()) - v.targets.numpy()
                curve.append(
                    [
                        float(abs(intervene.estimate(net, x) - y).mean()),
                        float(abs(err[early]).mean()),
                    ]
                )
                if step == 0:
                    restored = float(abs(err[late]).mean())
            if step < 100:
                opt.zero_grad()
                torch.nn.functional.smooth_l1_loss(
                    net(x), t.targets[ids].cuda(), beta=2.0
                ).backward()
                opt.step()
        clean = common.read(root / f"{seed}.json")["clean"]
        obs = {k: clean[k] for k in ("summary", "training", "signal")}
        obs["summary"]["mae"] = curve[-1][1]
        obs["training"] = {"lr": 0.0002, "train_val": curve}
        obs["signal"]["group_mae_bias"] = [
            [float(abs(err[g[:59]]).mean()), float(err[g[:59]].mean())] for g in groups
        ]
        result = {
            "obs": obs,
            "before": float(abs(err[late]).mean()),
            "restored": restored,
        }
        for mode in ("rule", "full"):
            result[mode] = diagnose.decide(obs, mode)
        common.save(dest, result)
        print(
            seed,
            curve[0],
            curve[-1],
            result["full"]["action"],
            result["rule"]["action"],
            flush=True,
        )


if __name__ == "__main__":
    main()
