"""P1 受控干预。验证数据前后分段。模型已在该验证集选轮，禁止视作独立检验。"""

import copy
import time

import numpy as np
import torch
from scipy.signal import filtfilt, iirnotch

from exp_agent.config import load_config
from worker.dataset import load_train_val_datasets
from worker.model import PPGHeartRateCNN
from worker.train_ppg_hr import seed_everything

from .common import ROOT, SEEDS, cell, read, save


def estimate(net, x):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(u) for u in x.split(128)]).cpu().numpy()


def cases(seed, train, val):
    seed_everything(seed)
    net = PPGHeartRateCNN().cuda()
    net.load_state_dict(torch.load(ROOT / f"base{seed}.pt", weights_only=True))
    x = val.windows.cuda()
    y = val.targets.numpy()
    base = estimate(net, x)
    groups = [
        np.flatnonzero(np.array(val.subject_ids) == s)
        for s in sorted(set(val.subject_ids))
    ]
    assert all(len(g) == 119 for g in groups)
    early = np.concatenate([g[:59] for g in groups])
    late = np.concatenate([g[60:] for g in groups])

    def score(pred, subset):
        return round(float(np.abs(pred[subset] - y[subset]).mean()), 5)

    # 1. 无扰动、单通道输出偏移、带外噪声及实际陷波处理。
    def spectral(arr):
        power = np.abs(np.fft.rfft(arr[:, 0], axis=1)) ** 2
        return round(float(power[:, 80:].sum() / power.sum()), 4)

    clean = x.cpu().numpy()
    hf = spectral(clean[early])
    baseline = read(cell(seed, 0))

    def pack(pred, target, after, lr=0.001, curve=None, energy=hf, cap=10, demand=10):
        per = []
        for g in groups:
            e = pred[g[:59]] - y[g[:59]]
            per.append([round(float(abs(e).mean()), 3), round(float(e.mean()), 3)])
        return {
            "before": score(pred, late),
            "after": score(after, late),
            "target": target,
            "summary": {
                "mae": score(pred, early),
                "remaining": cap,
                "requested": demand,
            },
            "training": {
                "lr": lr,
                "train_val": curve
                or [
                    [baseline["history"][baseline["epoch"] - 1][0], score(base, early)]
                ],
            },
            "signal": {"power_above_10Hz": energy, "group_mae_bias": per},
        }

    out = {"clean": pack(base, "keep", base)}
    k = int(np.random.default_rng(seed).integers(7))
    shifted = base.copy()
    shifted[groups[k]] += 20 if seed % 3 else -20
    out["group"] = pack(shifted, f"calibrate_{k + 1}", base)
    noise = (1.6 * np.sin(2 * np.pi * 20 * np.arange(1000) / 125)).astype("float32")
    dirty = clean + noise

    def infer(arr):
        arr = (arr - arr.mean(-1, keepdims=True)) / (arr.std(-1, keepdims=True) + 1e-6)
        return estimate(
            net, torch.tensor(arr.copy(), dtype=torch.float32, device="cuda")
        )

    filtered = filtfilt(*iirnotch(20, 10, fs=125), dirty, axis=-1)
    out["noise"] = pack(
        infer(dirty), "notch", infer(filtered), energy=spectral(dirty[early])
    )
    # 2. 固定学习率冲击与高心率小样本连续微调。记录真实变化，独立判定是否呈现过拟合迹象。
    for kind, lr in [("lr", 0.1), ("fit", 0.0002)]:
        alt = copy.deepcopy(net)
        opt = torch.optim.AdamW(alt.parameters(), lr=lr, weight_decay=0.0001)
        ids = (
            torch.randperm(len(train))[:64]
            if kind == "lr"
            else train.targets.topk(64).indices
        )
        xx = train.windows[ids].cuda()
        yy = train.targets[ids].cuda()
        curve = []
        for step in range(21):
            if step % 5 == 0:
                pred = estimate(alt, x)
                train_mae = float(abs(estimate(alt, xx) - yy.cpu().numpy()).mean())
                curve.append([round(train_mae, 4), score(pred, early)])
            if step < 20:
                alt.train()
                opt.zero_grad()
                torch.nn.functional.smooth_l1_loss(alt(xx), yy, beta=2.0).backward()
                opt.step()
        out[kind] = pack(
            pred, "reset_lr" if kind == "lr" else "rollback", base, lr, curve
        )
    # 3. 预算是调度约束，禁止把缩短的计划解释为已完成10轮。
    cap = [3, 5, 6, 7, 8][SEEDS.index(seed)]
    budget = pack(base, "limit_" + str(cap), base, cap=cap)
    budget.update(
        before=None,
        after=None,
        feasible_best=min(v for _, v in baseline["history"][:cap]),
    )
    out["budget"] = budget
    return out


if __name__ == "__main__":
    torch.set_num_threads(2)
    t, v = load_train_val_datasets(load_config().data_raw_dir)
    for seed in SEEDS:
        while not cell(seed, 0).exists():
            time.sleep(3)
        dest = ROOT / "cases" / f"{seed}.json"
        if not dest.exists():
            save(dest, cases(seed, t, v))
        print(seed, flush=True)
