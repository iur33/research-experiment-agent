"""预算与候选固定，编号仅用于寻址。"""

import itertools
import json
from pathlib import Path

ROOT = Path("runs/paired_v1")
SEEDS = [11, 23, 37, 42, 71]
SPACE = list(itertools.product([0.001, 0.0005, 0.002], [False, True], [0.1, 0.3]))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf8"
    )
    temp.replace(path)


def cell(seed, i):
    return ROOT / "pool" / f"{seed}_{i}.json"
