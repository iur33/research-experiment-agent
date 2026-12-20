"""单进程配对训练。每个候选重新初始化网络和优化器，数据常驻显存。"""

import time

import torch
from torch import nn

from exp_agent.config import load_config
from worker.dataset import load_train_val_datasets
from worker.model import PPGHeartRateCNN
from worker.train_ppg_hr import seed_everything

from .common import ROOT, SEEDS, SPACE, cell, save


def train(seed, idx, ds):
    start = time.perf_counter()
    lr, _filt, drop = SPACE[idx]
    seed_everything(seed)
    x, y, v, w, groups = ds
    net = PPGHeartRateCNN(hidden_channels=32, dropout=drop).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0001, fused=True)
    loss_fn = nn.SmoothL1Loss(beta=2.0)
    gen = torch.Generator().manual_seed(seed)
    history = []
    best = float("inf")
    for epoch in range(1, 11):
        net.train()
        total = torch.zeros((), device="cuda")
        # 各候选使用同种子和同顺序，保留最后一个不足64的批次。
        order = torch.randperm(len(x), generator=gen).cuda()
        for ids in order.split(64):
            opt.zero_grad(set_to_none=True)
            yy = y[ids]
            pred = net(x[ids])
            loss_fn(pred, yy).backward()
            opt.step()
            total += (pred.detach() - yy).abs().sum()
        net.eval()
        with torch.no_grad():
            err = torch.cat([net(z) for z in v.split(128)]) - w
            mae = err.abs().mean().item()
            history.append([round(total.item() / len(x), 5), round(mae, 5)])
            if mae < best:
                best = mae
                record = {
                    "epoch": epoch,
                    "mae": round(mae, 5),
                    "rmse": round(err.square().mean().sqrt().item(), 5),
                    "subjects": [
                        [
                            round(err[g].abs().mean().item(), 4),
                            round(err[g].mean().item(), 4),
                        ]
                        for g in groups
                    ],
                }
                if idx == 0:
                    torch.save(net.state_dict(), ROOT / f"base{seed}.pt")
    return {
        **record,
        "history": history,
        "seed": seed,
        "idx": idx,
        "params": SPACE[idx],
        "seconds": round(time.perf_counter() - start, 3),
    }


def main():
    cfg = load_config()
    ROOT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    data = {}
    for f in [False, True]:
        t, v = load_train_val_datasets(cfg.data_raw_dir, filter_ppg=f)
        assert len(t) == 4638 and len(v) == 833
        groups = [
            torch.tensor([u == s for u in v.subject_ids], device="cuda")
            for s in sorted(set(v.subject_ids))
        ]
        data[f] = (
            t.windows.cuda(),
            t.targets.cuda(),
            v.windows.cuda(),
            v.targets.cuda(),
            groups,
        )
    save(
        ROOT / "platform.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "train": len(t),
            "val": len(v),
        },
    )
    for seed in SEEDS:
        for idx, (_, f, _) in enumerate(SPACE):
            if cell(seed, idx).exists():
                continue
            result = train(seed, idx, data[f])
            save(cell(seed, idx), result)
            print(seed, idx, result["mae"], result["seconds"], flush=True)


if __name__ == "__main__":
    main()
