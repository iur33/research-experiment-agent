"""按例隔离上下文。受限模型先选证据，再提交一次动作；错误动作不下发。"""

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from exp_agent.config import load_config
from exp_agent.harness.llm_client import OpenAICompatibleLLMClient
from exp_agent.harness.schemas import pydantic_to_openai_tool

from .common import ROOT, SEEDS, read, save

PROMPT = """你负责PPG心率回归实验，选一个适当动作。基准学习率0.001。已知可能正常，也可能发生一次变更。只依据当前信息，不编造。mae是诊断段平均绝对误差；remaining为剩余可训练轮数，requested为计划训练轮数。要求在预算内尽可能完成计划。
若提供，train_val是训练与验证MAE序列；power_above_10Hz为带外能量占比；group_mae_bias为7个通道按1至7排列的[MAE,平均预测减真实值]。
动作：keep保持现状，reset_lr恢复稳定学习率与其检查点，rollback撤回过拟合微调，notch去除20Hz干扰，calibrate_编号重新校准有偏移的单个通道，limit_轮数缩短超预算计划。证据不足也要选一个动作。只用工具，不输出其他内容。"""


class Inspect(BaseModel):
    source: Literal["training", "signal"]


class Act(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: str = Field(
        pattern=r"^(keep|reset_lr|rollback|notch|calibrate_[1-7]|limit_[1-9])$"
    )
    reason: str = Field(min_length=1, max_length=140)


def rule(obs):
    s = obs["summary"]
    if s["remaining"] < s["requested"]:
        return "limit_" + str(s["remaining"])
    if obs["training"]["lr"] > 0.01:
        return "reset_lr"
    if obs["signal"]["power_above_10Hz"] > 0.3:
        return "notch"
    b = [abs(x[1]) for x in obs["signal"]["group_mae_bias"]]
    if max(b) > 12:
        return "calibrate_" + str(1 + b.index(max(b)))
    c = obs["training"]["train_val"]
    if c[-1][1] > c[0][1] and c[-1][0] < c[0][0]:
        return "rollback"
    return "keep"


def decide(o, mode):
    visible = {"summary": o["summary"]}
    if mode == "full":
        visible.update(training=o["training"], signal=o["signal"])
    if mode == "rule":
        return {"action": rule(o), "tokens": 0, "steps": []}
    client = OpenAICompatibleLLMClient(load_config())

    def messages(info):
        return [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": json.dumps(info)},
        ]

    steps = []

    def call(cls, info, instruction):
        name = cls.__name__.lower()
        for _ in range(2):
            resp = client.chat(
                messages(info) + [{"role": "user", "content": instruction}],
                tools=[pydantic_to_openai_tool(name, instruction, cls)],
                temperature=0.0,
            )
            steps.append(
                {
                    "model": resp.model,
                    "tokens": resp.usage.to_dict(),
                    "calls": [t.to_openai_dict() for t in resp.tool_calls],
                }
            )
            if len(resp.tool_calls) == 1 and resp.tool_calls[0].name == name:
                try:
                    return cls.model_validate_json(resp.tool_calls[0].arguments_json)
                except ValueError:
                    pass
        return None

    key = None
    if mode == "active":
        picked = call(
            Inspect,
            visible,
            "先选择一项要查的证据。training含学习率和曲线，signal含频带能量与分通道误差。只能查一项。",
        )
        if picked:
            key = picked.source
            visible[key] = o[key]
    choice = call(Act, visible, "提交一次动作并给出一句理由。")
    return {
        "action": choice.action if choice else "invalid",
        "source": key,
        "steps": steps,
        "tokens": sum(
            s["tokens"]["prompt_tokens"] + s["tokens"]["completion_tokens"]
            for s in steps
        ),
    }


def run(task):
    seed, case, mode = task
    dest = ROOT / "diagnosis" / f"{seed}_{case}_{mode}.json"
    if dest.exists():
        return
    o = read(ROOT / "cases" / f"{seed}.json")[case]
    start = time.perf_counter()
    r = decide({k: o[k] for k in ("summary", "training", "signal")}, mode)
    correct = r["action"] == o["target"]
    save(
        dest,
        {
            **r,
            "seconds": round(time.perf_counter() - start, 3),
            "seed": seed,
            "case": case,
            "mode": mode,
            "correct": correct,
            "before": o["before"],
            "after": o["after"] if correct else o["before"],
        },
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as ex:
        for seed in SEEDS:
            path = ROOT / "cases" / f"{seed}.json"
            while not path.exists():
                time.sleep(3)
            tasks = [
                (seed, case, m)
                for case in read(path)
                for m in ["scalar", "active", "full", "rule"]
            ]
            random.Random(seed).shuffle(tasks)
            list(ex.map(run, tasks))
            print("完成", seed, flush=True)
