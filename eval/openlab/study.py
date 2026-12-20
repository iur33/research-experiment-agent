"""P3 tool-use experiment. Only front observations are supplied to the client."""

import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, Field

from eval.paired.challenge import policies
from eval.paired.common import save
from exp_agent.config import load_config
from exp_agent.harness.llm_client import OpenAICompatibleLLMClient
from exp_agent.harness.schemas import ToolExecutionResult
from exp_agent.harness.tools import ToolRegistry

from .data import BASE, CASES, ROOT, SEEDS, Lab
from .numeric import execute

V2 = "--revised" in sys.argv
DETAIL = """train_val为各步[训练MAE,验证MAE]，不是人号。overview的corr为当前与健康波形的平均相关系数，负相关表示方向相反；peak_Hz为10Hz以上最强频点，fraction是这个频点占总功率比例，接近零的峰也有频率，不能只看频率。每轮读新结果再决定。groups是完整列表，若要保留前次有效操作须重写。所有简述各限40字。必须只调用一个工具，不要输出正文。"""
MODES = ["fixed", "ledger", "code", "both"]
COMMON = """你负责诊断PPG心率网络。用一次诊断和三次验证降低未来MAE。可能无异常、单故障或多故障，训练日志可能过时。high为10Hz以上功率比例，delta为7人相对健康参考的平均预测偏差变化（bpm），正为高估。每次提交完整方案，从原始输入重做，互相替换。flip翻转极性，hz为陷波频率(0关闭或10至30Hz)，groups为同时校准的人号列表(1至7，最多2人)，校准将减去当前方案的前段delta。可组合。不得重复。每轮只调用指定工具一次。最终程序自动选择前段MAE最低且至少改善0.15的方案，否则保持。"""
HELP = """自行写一段受限Python诊断代码。只允许简单赋值，多行或分号分隔，最后用out=[标量,...]返回至多16个数。已有一维数组P为平均归一化功率谱，F为对应Hz，501点步长0.125从0开始。D为delta，A/B为前段两半的delta，C为7人当前与健康波形相关系数。支持 + - * /，简单比较，索引和切片，单参数mean std median sum max min abs sqrt argmax argmin。索引从0起。禁止import、循环、属性、np前缀、字典、字符串。purpose注明输出顺序。"""
FIXED = """从标准诊断中选一项。overview返回10Hz以上峰频、峰功率占比、平均波形相关。time返回前段两半分人偏差。correlation返回7人波形相关。"""
HYP = """显式管理假设。hypothesis写本轮假设，alternative写竞争解释，predict_gain写相对上一最佳MAE预计下降的bpm，revision说明如何根据上轮证据排除或修订假设。优先区分解释，关注已否定的操作。"""


class Diagnostic(BaseModel):
    purpose: str
    test: Literal["overview", "time", "correlation"]


class Program(BaseModel):
    purpose: str
    code: str = Field(max_length=600)


class Action(BaseModel):
    flip: bool
    hz: float = Field(ge=0, le=30)
    groups: list[int] = Field(max_length=2)
    plan: str


class Hypothesis(Action):
    hypothesis: str
    alternative: str
    predict_gain: float
    revision: str


def stand(a, test):
    i = int(np.argmax(a["P"][80:])) + 80

    def vec(x):
        return [round(float(v), 5) for v in x]

    if test == "overview":
        return {
            "peak_Hz": float(a["F"][i]),
            "fraction": round(float(a["P"][i]), 6),
            "corr": round(float(a["C"].mean()), 4),
        }
    if test == "time":
        return {"early": vec(a["A"]), "later": vec(a["B"])}
    return {"corr": vec(a["C"])}


def choose(lab, acts):
    b = min([BASE] + acts, key=lambda x: lab.obs(x)["mae"])
    return b if lab.obs(BASE)["mae"] - lab.obs(b)["mae"] >= 0.15 else BASE


def action(a):
    if (
        (a.hz and a.hz < 10)
        or not set(a.groups) <= set(range(1, 8))
        or len(set(a.groups)) != len(a.groups)
    ):
        raise ValueError("invalid")
    return (a.flip, round(a.hz, 3), tuple(sorted(a.groups)))


def rule(lab, a):
    diag = stand(a, "overview")
    f = diag["corr"] < 0
    hz = diag["peak_Hz"] if diag["fraction"] > 0.05 else 0
    acts = []
    for _ in range(3):
        b = choose(lab, acts)
        d = lab.obs(b)["delta"]
        ranks = sorted(range(7), key=lambda i: -abs(d[i]))
        gs = tuple(sorted(i + 1 for i in ranks[:2] if abs(d[i]) > 6))
        candidates = [
            (f, hz, ()),
            (f, hz, gs),
            (f, hz, (ranks[0] + 1,)),
            (not f, hz, gs),
            (not f, hz, ()),
            (f, 0, gs),
            (not f, 0, ()),
            (False, 14, ()),
        ]
        acts.append(next(x for x in candidates if x != BASE and x not in acts))
    return acts


def legacy(lab, arr):
    class Views(dict):
        def __missing__(self, k):
            f, h, g = map(int, k.split("-"))
            return lab.obs((bool(f), h, (g,) if g else ()))

    _, _, acts = policies(
        {
            "high": float(arr["P"][80:].sum()),
            "healthy_bias": lab.ref.mean(1).tolist(),
            "train_val": lab.logs,
        },
        Views(),
    )
    return [(f, h, (g,) if g else ()) for f, h, g in acts]


def invoke(client, typ, name, system, info):
    reg = ToolRegistry()
    reg.register(
        name,
        "提交本步参数",
        typ,
        lambda a: ToolExecutionResult(ok=True, data=a.model_dump()),
    )
    response = client.chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(info, ensure_ascii=False)},
        ],
        tools=reg.openai_tools(),
        temperature=0.0,
    )
    obj = None
    if len(response.tool_calls) == 1:
        call = response.tool_calls[0]
        result = reg.dispatch(call.name, call.arguments_json)
        if result.ok:
            obj = typ(**result.data)
    return obj, response.usage.prompt_tokens + response.usage.completion_tokens


def run(pair):
    seed, case, mode = pair
    dest = ROOT / ("revised" if V2 else "results") / f"{seed}_{case}_{mode}.json"
    if dest.exists():
        return
    start = time.perf_counter()
    lab = labs[seed, case]
    arrays = lab.arrays()
    info = {
        "original": lab.obs(BASE),
        "high": round(float(arrays["P"][80:].sum()), 5),
        "train_val": lab.logs,
    }
    if V2:
        info["overview"] = stand(arrays, "overview")
    tokens = 0
    log = []
    if mode in ("rule", "legacy"):
        acts = (rule if mode == "rule" else legacy)(lab, arrays)
        info["diagnostic"] = stand(arrays, "overview") if mode == "rule" else None
    else:
        client = OpenAICompatibleLLMClient(load_config())
        coding = mode in ("code", "both")
        ledger = mode in ("ledger", "both")
        obj, tokens = invoke(
            client,
            Program if coding else Diagnostic,
            "diagnose",
            COMMON
            + (DETAIL if V2 else "")
            + (HELP if coding else FIXED)
            + (
                "禁止硬编码观测值。用未直接给出的数组信息计算可验证指标。仅有P F D A B C六个变量。"
                if V2 and coding
                else ""
            ),
            info,
        )
        info["diagnosis"] = obj.model_dump() if obj else None
        try:
            info["diagnostic"] = (
                execute(obj.code, arrays) if coding else stand(arrays, obj.test)
            )
        except (
            TypeError,
            ValueError,
            KeyError,
            IndexError,
            ArithmeticError,
            AttributeError,
            SyntaxError,
            RecursionError,
        ) as e:
            info["diagnostic"] = {"error": type(e).__name__}
        acts = []
        info["history"] = log
        for step in range(3):
            info["remaining"] = 3 - step
            before = choose(lab, acts)
            obj, n = invoke(
                client,
                Hypothesis if ledger else Action,
                "probe",
                COMMON
                + (
                    DETAIL
                    + "只提交一个全新probe，plan写一句话，即使已恢复也可做反证对照。"
                    if V2
                    else ""
                )
                + "plan简要给出实验预期。"
                + (HYP if ledger else ""),
                info,
            )
            tokens += n
            record = {"proposal": obj.model_dump() if obj else None}
            try:
                act = action(obj)
                if act == BASE or act in acts:
                    raise ValueError("duplicate")
            except (ValueError, AttributeError):
                record["error"] = "无效、空或重复，消耗一次机会"
            else:
                acts.append(act)
                result = lab.obs(act)
                record["feedback"] = result
                if ledger:
                    gain = round(lab.obs(before)["mae"] - result["mae"], 5)
                    record["ledger"] = {
                        "gain": gain,
                        "predicted": obj.predict_gain,
                        "supported": gain >= 0.15,
                        "previous_best": before,
                        "current_best": choose(lab, acts),
                    }
            log.append(record)
    best = choose(lab, acts)
    save(
        dest,
        {
            "seed": seed,
            "case": case,
            "mode": mode,
            "model": load_config().llm_model_id if tokens else None,
            "context": info,
            "actions": acts,
            "chosen": best,
            "before": lab.score(BASE),
            "late": lab.score(best),
            "tokens": tokens,
            "seconds": round(time.perf_counter() - start, 3),
        },
    )
    print(seed, case, mode, len(acts), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    labs = {(s, c): Lab(s, c) for s in SEEDS for c in CASES}
    tasks = [(s, c, m) for s, c in labs for m in ["legacy", "rule"] + MODES]
    random.Random(151).shuffle(tasks)
    with ThreadPoolExecutor(max_workers=4 if V2 else 5) as ex:
        list(ex.map(run, tasks))
