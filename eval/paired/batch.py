"""Three precommitted interventions without intermediate feedback."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel, Field

from exp_agent.config import load_config
from exp_agent.harness.llm_client import OpenAICompatibleLLMClient
from exp_agent.harness.schemas import pydantic_to_openai_tool

from .challenge import BASE, PROMPT, ROOT, Probe, choose, key
from .common import read, save


class Batch(BaseModel):
    probes: list[Probe] = Field(min_length=3, max_length=3)


def play(path):
    dest = ROOT / "batch" / path.name
    if dest.exists():
        return
    d = read(path)
    obs = {k: v["obs"] for k, v in d["cells"].items()}
    client = OpenAICompatibleLLMClient(load_config())
    prompt = (
        PROMPT.replace("逐次依据返回结果改进", "事先一次性制定三个方案")
        .replace(
            "每步只调用一次probe",
            "只调用一次batch，同时提交3个不同的非空操作，不提供中间反馈",
        )
        .replace("3次后停止，仅简短总结。", "")
    )
    start = time.perf_counter()
    response = client.chat(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps({**d["meta"], **obs[key(BASE)]})},
        ],
        tools=[pydantic_to_openai_tool("batch", "一次提交三个方案", Batch)],
        temperature=0.0,
    )
    actions = []
    plans = []
    if response.tool_calls:
        try:
            args = Batch.model_validate_json(response.tool_calls[0].arguments_json)
            for x in args.probes:
                item = (x.flip, x.hz, x.group)
                if item != BASE and item not in actions:
                    actions.append(item)
                    plans.append(x.prediction)
        except ValueError:
            pass
    choice = choose(obs, actions)
    save(
        dest,
        {
            "actions": actions,
            "plans": plans,
            "choice": choice,
            "late": d["cells"][key(choice)]["late"],
            "tokens": response.usage.prompt_tokens + response.usage.completion_tokens,
            "seconds": time.perf_counter() - start,
            "model": response.model,
        },
    )
    print(path.name, len(actions), flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(play, sorted((ROOT / "pool").glob("*.json"))))
