"""真实训练池上的盲选评测。策略只能通过受限接口逐次取得反馈。"""

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor

import optuna
from pydantic import BaseModel, ConfigDict, Field

from exp_agent.config import load_config
from exp_agent.harness.llm_client import OpenAICompatibleLLMClient
from exp_agent.harness.loop import AgentLoop
from exp_agent.harness.schemas import ToolExecutionResult
from exp_agent.harness.tools import ToolRegistry

from .common import ROOT, SEEDS, SPACE, cell, read, save


class Pick(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int = Field(ge=0, le=11)
    reason: str = Field(min_length=1, max_length=180)


class MemorySink:
    def __init__(self):
        self.events = []

    def append(self, event_type, payload):
        item = {"event": event_type, "payload": payload}
        self.events.append(item)
        return item


def observe(seed, i, full):
    r = read(cell(seed, i))
    result = {"index": i, "mae": r["mae"]}
    if full:
        result.update(train_val_by_epoch=r["history"], subject_mae_bias=r["subjects"])
    return result


def agent(seed, name):
    full = name == "full"
    chosen = [0]
    why = []
    registry = ToolRegistry()

    def query(args):
        if args.index in chosen or len(chosen) >= 5:
            return ToolExecutionResult(
                ok=False,
                error_type="budget_or_duplicate",
                error="选择未尝试的编号，最多5组",
            )
        chosen.append(args.index)
        why.append(args.reason)
        return ToolExecutionResult(
            ok=True,
            data={**observe(seed, args.index, full), "remaining": 5 - len(chosen)},
        )

    registry.register(
        "trial",
        "查询一组新实验结果。index为编号，reason为基于已有结果的简短选择理由。",
        Pick,
        query,
    )
    prompt = """你是REA实验决策者。目标是在5次试验内使最佳验证MAE尽可能低。任务是8秒PPG估计心率，一维CNN，每次10轮。
候选为编号对应的[学习率,是否0.5至8Hz带通滤波,dropout]。0号基线已计入5次。一次只调用一次trial，等待结果后再选择。不得重复。剩余次数为0后只输出最佳编号。数值单位bpm。若有附加观测，曲线为逐轮[训练,验证]，分人为[MAE,预测减真实的偏差]。
候选""" + json.dumps(dict(enumerate(SPACE)))
    sink = MemorySink()
    loop = AgentLoop(
        OpenAICompatibleLLMClient(load_config()),
        registry,
        sink,
        max_steps=8,
        max_experiments=5,
        temperature=0.0,
        system_prompt=prompt,
    )
    sm = loop.run(
        goal="已知基线" + json.dumps(observe(seed, 0, full)) + "，请再选4组。",
        session_id=f"pair{seed}_{name}",
    )
    if sm.status == "error":
        raise RuntimeError("模型接口失败，未将失败结果计入搜索")
    return {
        "ids": chosen,
        "reasons": why,
        "tokens": sm.total_prompt_tokens + sm.total_completion_tokens,
        "hit": sm.total_cache_hit_tokens,
        "steps": sm.steps_used,
        "status": sm.status,
        "responses": [
            e["payload"] for e in sink.events if e["event"] == "llm_response"
        ],
    }


def baseline(seed, name):
    if name == "grid":
        return [0, 4, 8, 3, 7]
    if name == "random":
        return [0] + random.Random(seed).sample(range(1, 12), 4)
    if name == "rule":
        best = (
            2 if observe(seed, 2, False)["mae"] < observe(seed, 0, False)["mae"] else 0
        )
        return [0, 2, best + 1, best + 4, best + 8]
    # TPE建议重复时放弃该提议，不把已有分数再次用于拟合。
    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(
            seed=seed, n_startup_trials=2, constant_liar=True, multivariate=True
        )
    )
    study.enqueue_trial(dict(zip(["lr", "filter", "dropout"], SPACE[0])))
    chosen = []
    for _ in range(200):
        tr = study.ask()
        idx = SPACE.index(
            (
                tr.suggest_categorical("lr", [0.001, 0.0005, 0.002]),
                tr.suggest_categorical("filter", [False, True]),
                tr.suggest_categorical("dropout", [0.1, 0.3]),
            )
        )
        if idx in chosen:
            continue
        study.tell(tr, observe(seed, idx, False)["mae"])
        chosen.append(idx)
        if len(chosen) == 5:
            return chosen, len(study.trials) - 5
    raise RuntimeError("TPE未找到足够的不同组合")


def play(pair):
    seed, name = pair
    path = ROOT / "search" / f"{seed}_{name}.json"
    if path.exists():
        return
    start = time.perf_counter()
    if name == "tpe":
        ids, duplicates = baseline(seed, name)
        result = {"ids": ids, "rejected_proposals": duplicates}
    else:
        result = (
            agent(seed, name)
            if name in ("mae", "full")
            else {"ids": baseline(seed, name)}
        )
    result.update(
        seed=seed, strategy=name, seconds=round(time.perf_counter() - start, 3)
    )
    save(path, result)
    print(seed, name, result["ids"], flush=True)


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with ThreadPoolExecutor(max_workers=2) as ex:
        for s in SEEDS:
            while not all(cell(s, i).exists() for i in range(12)):
                time.sleep(3)
            list(
                ex.map(
                    play,
                    [(s, n) for n in ["grid", "random", "tpe", "rule", "mae", "full"]],
                )
            )
