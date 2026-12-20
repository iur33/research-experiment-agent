"""New CUDA checkpoints and hidden interventions for the final paired evaluation."""

from pathlib import Path

import numpy as np
import torch
from scipy.signal import filtfilt, iirnotch

from eval.paired import pool
from eval.paired.common import save
from eval.paired.intervene import estimate
from exp_agent.config import load_config
from worker.dataset import load_train_val_datasets
from worker.model import PPGHeartRateCNN

ROOT = Path("runs/openlab")
SEEDS = [151, 163, 179]
CASES = ["normal", "tone", "flip", "stale", "temporary", "double", "stack", "broad"]
BASE = (False, 0, ())


def prepare():
    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True, parents=True)
    pool.ROOT = ROOT
    t, v = load_train_val_datasets(load_config().data_raw_dir)
    ix = np.array(
        [
            np.flatnonzero(np.array(v.subject_ids) == s)
            for s in sorted(set(v.subject_ids))
        ]
    )
    assert ix.shape == (7, 119)
    groups = [
        torch.tensor([u == s for u in v.subject_ids], device="cuda")
        for s in sorted(set(v.subject_ids))
    ]
    ds = t.windows.cuda(), t.targets.cuda(), v.windows.cuda(), v.targets.cuda(), groups
    for j, seed in enumerate(SEEDS):
        f = ROOT / f"train{seed}.json"
        if not f.exists():
            save(f, pool.train(seed, 0, ds))
        net = PPGHeartRateCNN().cuda()
        net.load_state_dict(torch.load(ROOT / f"base{seed}.pt", weights_only=True))
        ref = estimate(net, v.windows.cuda()) - v.targets.numpy()
        for case in CASES:
            x = v.windows.numpy().copy()
            y = np.zeros_like(ref)
            freq = [13.25, 18.75, 24.5][j]
            if case in ("flip", "stack"):
                x *= -1
            if case in ("tone", "stack"):
                x += 1.35 * np.sin(2 * np.pi * freq * np.arange(1000) / 125 + 0.2 * j)
            if case == "broad":
                x += np.random.default_rng(seed).normal(0, 1.5, size=x.shape)
            if case in ("stale", "temporary", "double", "stack"):
                g = ix[[1, 4, 0][j]]
                y[g[:59] if case == "temporary" else g] = (-1) ** j * 17
            if case == "double":
                y[ix[[3, 2, 5][j]]] = -14 * (-1) ** j
            np.savez(
                ROOT / f"{seed}_{case}.npz",
                x=x,
                clean=v.windows.numpy(),
                ix=ix,
                ref=ref,
                offset=y,
                target=v.targets.numpy(),
            )
        print(seed, flush=True)


class Lab:
    def __init__(self, seed, case):
        with np.load(ROOT / f"{seed}_{case}.npz") as d:
            self.x = d["x"]
            self.ix = d["ix"]
            self.ref = d["ref"][self.ix[:, :59]]
            self.clean = d["clean"]
            self.offset = d["offset"]
            self.target = d["target"]
        self.net = PPGHeartRateCNN().cuda()
        self.net.load_state_dict(torch.load(ROOT / f"base{seed}.pt", weights_only=True))
        self.cache = {}
        self.logs = [[4, 3], [1, 11]] if case == "stale" else [[3, 4], [3, 4]]

    def apply(self, act):
        flip, hz, groups = act
        if (flip, hz) not in self.cache:
            z = -self.x if flip else self.x
            if hz:
                z = filtfilt(*iirnotch(hz, 12, fs=125), z, axis=-1)
            z = (z - z.mean(-1, keepdims=True)) / (z.std(-1, keepdims=True) + 1e-6)
            pred = estimate(
                self.net, torch.tensor(z.copy(), device="cuda", dtype=torch.float32)
            )
            self.cache[flip, hz] = (pred - self.target + self.offset)[self.ix]
        err = self.cache[flip, hz].copy()
        for i in groups:
            err[i - 1] -= (err[i - 1, :59] - self.ref[i - 1]).mean()
        return err

    def arrays(self):
        x = self.x[self.ix[:, :59], 0, :].reshape(-1, 1000)
        clean = self.clean[self.ix[:, :59], 0, :].reshape(-1, 1000)
        power = (abs(np.fft.rfft(x)) ** 2).mean(0)
        delta = self.apply(BASE)[:, :59] - self.ref
        return {
            "P": power / power.sum(),
            "F": np.arange(501) / 8,
            "D": delta.mean(1),
            "A": delta[:, :29].mean(1),
            "B": delta[:, 29:].mean(1),
            "C": ((x * clean).mean(1) / (x.std(1) * clean.std(1) + 1e-6))
            .reshape(7, 59)
            .mean(1),
        }

    def obs(self, act):
        e = self.apply(act)[:, :59]
        return {
            "mae": round(float(abs(e).mean()), 5),
            "delta": [round(float(v), 3) for v in (e - self.ref).mean(1)],
        }

    def score(self, act):
        return round(float(abs(self.apply(act)[:, 60:]).mean()), 5)


if __name__ == "__main__":
    prepare()
