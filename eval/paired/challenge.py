"""P2. Bounded counterfactual probes on frozen CUDA networks."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, Field
from scipy.signal import filtfilt, iirnotch

from exp_agent.config import load_config
from exp_agent.harness.llm_client import OpenAICompatibleLLMClient
from exp_agent.harness.loop import AgentLoop
from exp_agent.harness.schemas import ToolExecutionResult
from exp_agent.harness.tools import ToolRegistry
from worker.dataset import load_train_val_datasets
from worker.model import PPGHeartRateCNN

from .audit import curve_first
from .common import read, save
from .intervene import estimate
from .reference import SEEDS
from .search import MemorySink

ROOT = Path("runs/challenge_lab")
CASES = [
    "clean",
    "tone",
    "reverse",
    "stale",
    "transient",
    "tone_shift",
    "reverse_shift",
    "triple",
]
BASE = (False, 0, 0)


class Probe(BaseModel):
    flip: bool
    hz: Literal[0, 14, 20]
    group: int = Field(ge=0, le=7)
    prediction: str = Field(min_length=1, max_length=180)


def prepare(confirmation=False):
    torch.set_num_threads(2)
    _, v = load_train_val_datasets(load_config().data_raw_dir)
    groups = [
        np.flatnonzero(np.array(v.subject_ids) == s) for s in sorted(set(v.subject_ids))
    ]
    assert [len(g) for g in groups] == [119] * 7
    x = v.windows.numpy()
    for j, seed in enumerate(SEEDS):
        model = PPGHeartRateCNN().cuda()
        model.load_state_dict(
            torch.load(Path("runs/reference") / f"base{seed}.pt", weights_only=True)
        )

        def predict(arr, model=model):
            return (
                estimate(
                    model, torch.tensor(arr.copy(), device="cuda", dtype=torch.float32)
                )
                - v.targets.numpy()
            )

        ref = predict(x)
        normal = np.array([ref[g[:59]].mean() for g in groups])
        for case in CASES:
            dest = (
                ROOT
                / ("confirmation" if confirmation else "pool")
                / f"{seed}_{case}.json"
            )
            if dest.exists():
                continue
            dirty = x.copy()
            if case.startswith("reverse") or case == "triple":
                dirty *= -1
            if case.startswith("tone") or case == "triple":
                dirty += 1.6 * np.sin(2 * np.pi * 14 * np.arange(1000) / 125)
            power = (
                np.abs(
                    np.fft.rfft(
                        dirty[np.concatenate([g[:59] for g in groups])], axis=-1
                    )
                )
                ** 2
            )
            energy = float(power[..., 80:].sum() / power.sum())
            cells = {}
            for flip in (False, True):
                for hz in (0, 14, 20):
                    z = dirty * (-1 if flip else 1)
                    if hz:
                        z = filtfilt(*iirnotch(hz, 10, fs=125), z, axis=-1)
                    z = (z - z.mean(-1, keepdims=True)) / (
                        z.std(-1, keepdims=True) + 1e-6
                    )
                    err = predict(z)
                    if case in (
                        "stale",
                        "transient",
                        "tone_shift",
                        "reverse_shift",
                        "triple",
                    ):
                        g = groups[(2 * j + 1) % 7]
                        err[g[:59] if case == "transient" else g] += 18 * (-1) ** j
                    for k in range(8):
                        e = err.copy()
                        if k:
                            g = groups[k - 1]
                            e[g] -= e[g[:59]].mean() - normal[k - 1]
                        front = np.array([e[g[:59]] for g in groups])
                        cells[key((flip, hz, k))] = {
                            "obs": {
                                "mae": round(float(abs(front).mean()), 5),
                                "delta": (front.mean(1) - normal).round(3).tolist(),
                            },
                            "late": round(
                                float(np.mean([abs(e[g[60:]]).mean() for g in groups])),
                                5,
                            ),
                        }
                        if confirmation:
                            cells[key((flip, hz, k))].update(
                                check=float(
                                    np.mean([abs(e[g[60:70]]).mean() for g in groups])
                                ),
                                tail=float(
                                    np.mean([abs(e[g[71:]]).mean() for g in groups])
                                ),
                            )
            if confirmation:
                original = read(ROOT / "pool" / dest.name)["cells"]
                assert all(
                    abs(c["late"] - original[i]["late"]) < 1e-4
                    for i, c in cells.items()
                )
            # Simulated stale telemetry, never modifies the current checkpoint.
            meta = {
                "high": round(energy, 4),
                "healthy_bias": normal.round(3).tolist(),
                "train_val": [[4, 3], [1, 12]] if case == "stale" else [[2, 3], [2, 3]],
            }
            save(dest, {"meta": meta, "cells": cells})
        print(seed, flush=True)


def key(a):
    return f"{int(a[0])}-{a[1]}-{a[2]}"


def choose(obs, actions):
    best = min([BASE] + actions, key=lambda a: obs[key(a)]["mae"])
    return best if obs[key(BASE)]["mae"] - obs[key(best)]["mae"] >= 0.15 else BASE


def policies(meta, obs, frequencies=(14, 20)):
    freq1, freq2 = frequencies
    b = obs[key(BASE)]
    old = curve_first(
        {
            "summary": {"remaining": 10, "requested": 10},
            "training": {"lr": 0.001, "train_val": meta["train_val"]},
            "signal": {
                "power_above_10Hz": meta["high"],
                "group_mae_bias": [
                    [0, x + y] for x, y in zip(meta["healthy_bias"], b["delta"])
                ],
            },
        }
    )
    initial = (
        False,
        20 if old == "notch" else 0,
        int(old[-1]) if old.startswith("calibrate") else 0,
    )
    actions = []
    for _ in range(3):
        flip, hz, k = choose(obs, actions)
        d = obs[key((flip, hz, k))]["delta"]
        g = 1 + int(np.argmax(np.abs(d)))
        new = []
        if not hz and meta["high"] > 0.3:
            new.extend([(flip, freq1, k), (flip, freq2, k)])
        if not k and abs(d[g - 1]) > 6:
            new.append((flip, hz, g))
        new.extend(
            [(not flip, hz, k), (flip, freq1, k), (flip, freq2, k), (flip, hz, g)]
        )
        actions.append(next(a for a in new if a != BASE and a not in actions))
    return old, initial, actions


PROMPT = """你是REA，诊断PPG心率模型。你有3次小实验机会，自行提出可证伪的假设，逐次依据返回结果改进，让后续窗口MAE降低。故障可能没有、单个或叠加，日志可能滞后。high为10Hz以上能量占比，train_val是日志，delta是各人相对健康偏差的变化，按1到7排列。每次从原始状态指定完整方案，flip表示反转波形极性，hz为陷波频率（0关闭），group为校准一人的输出偏差至健康参考（0关闭）。允许组合。每步只调用一次probe，prediction简述依据和可检验预期。不要重复。系统自动采用验证MAE最小且改善至少0.15的方案，否则保持。3次后停止，仅简短总结。"""


def agent(meta, obs):
    registry = ToolRegistry()
    actions = []
    plans = []

    def probe(a):
        item = (a.flip, a.hz, a.group)
        if item == BASE or item in actions or len(actions) >= 3:
            return ToolExecutionResult(
                ok=False, error_type="invalid", error="重复、空操作或预算不足"
            )
        actions.append(item)
        plans.append(a.prediction)
        return ToolExecutionResult(
            ok=True, data=dict(**obs[key(item)], remaining=3 - len(actions))
        )

    registry.register("probe", "评估一个方案，只返回前段结果。", Probe, probe)
    sink = MemorySink()
    sm = AgentLoop(
        OpenAICompatibleLLMClient(load_config()),
        registry,
        sink,
        max_steps=6,
        max_experiments=3,
        temperature=0.0,
        system_prompt=PROMPT,
    ).run(goal=json.dumps(dict(**meta, **obs[key(BASE)])), session_id="probe")
    return {
        "actions": actions,
        "plans": plans,
        "status": sm.status,
        "model": load_config().llm_model_id,
        "tokens": sm.total_prompt_tokens + sm.total_completion_tokens,
        "seconds": sm.elapsed_sec,
        "calls": [
            len(e["payload"]["tool_calls"])
            for e in sink.events
            if e["event"] == "llm_response"
        ],
    }


def run(path):
    dest = ROOT / "scores" / path.name
    if dest.exists():
        return
    data = read(path)
    meta = data["meta"]
    cells = data["cells"]
    obs = {k: v["obs"] for k, v in cells.items()}
    old, first, actions = policies(meta, obs)
    a = agent(meta, obs)
    if a["status"] == "error" and len(a["actions"]) < 3:
        raise RuntimeError("incomplete API session")
    choices = {
        "base": BASE,
        "old": first,
        "greedy": choose(obs, actions),
        "one": choose(obs, a["actions"][:1]),
        "agent": choose(obs, a["actions"]),
    }
    save(
        dest,
        {
            "old": old,
            "greedy": actions,
            "agent": a,
            "choices": choices,
            "late": {k: cells[key(v)]["late"] for k, v in choices.items()},
        },
    )
    print(dest.name, a["status"], len(a["actions"]), flush=True)


if __name__ == "__main__":
    prepare()
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(run, sorted((ROOT / "pool").glob("*.json"))))
