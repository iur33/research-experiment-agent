"""固定案例逐条记录原始观测，Docker 测试可在独立主机运行。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from eval.fault_injector import probe
from exp_agent.harness.context import compact
from exp_agent.harness.guardrails import publish


def benchmark():
    cases = yaml.safe_load(Path(__file__).with_name("cases.yaml").read_text())
    out = {}
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        for case in cases["runtime"]:
            out[case] = {v: probe(root / case / v, case, v) for v in ["v1", "v2"]}
        # 固定候选草稿，V1 原文发布，V2 按会话记录重新生成。
        for case in cases["finish"]:
            path = root / case / "exp01"
            path.mkdir(parents=True)
            if case != "missing":
                (path / "metrics.json").write_text(
                    json.dumps(
                        {
                            "run_id": "exp01",
                            "split_evaluated": "test"
                            if case == "test_split"
                            else "val",
                            "status": "succeeded",
                            "best_val_mae": 3.21,
                            "best_val_rmse": 4.71,
                            "best_epoch": 4,
                        }
                    )
                )
            draft = {
                "wrong_number": "exp01 MAE=0.1000",
                "invented_run": "ghost MAE=3.2100",
            }.get(case, "exp01 MAE=3.2100")
            ok, report = publish(path.parent, ["exp01"])
            out[case] = {"draft": draft, "published": ok, "report": report}
        raw = json.dumps(
            {
                "ok": True,
                "data": {
                    "lines": ["epoch " + str(i) + " loss=0.1234" for i in range(1000)]
                },
            }
        )
        out["context"] = [
            len(raw),
            len(compact([{"role": "tool", "content": raw}])[0]["content"]),
        ]
    return out


if __name__ == "__main__":
    print(json.dumps(benchmark(), ensure_ascii=False, indent=2))
