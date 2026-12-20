"""限制发给模型的日志体积，SQLite 和原始文件仍可完整回查。"""

import json
from collections import deque


def log_slice(path, keyword, limit):
    tail = deque(maxlen=limit)
    total = hits = 0
    for total, line in enumerate(path.open(encoding="utf8", errors="replace"), 1):
        if not keyword or keyword.casefold() in line.casefold():
            hits += 1
            tail.append(line.rstrip())
    return total, hits, list(tail)


def compact(messages, cap=4000):
    result = []
    for msg in messages:
        if msg["role"] == "tool" and len(msg["content"]) > cap:
            # 仅替换观测内容，不丢弃工具调用与回复的配对关系。
            obj = json.loads(msg["content"])
            data = obj.get("data") or {}
            short = {
                k: data[k]
                for k in ("run_id", "status", "best_val_mae", "matched_lines")
                if k in data
            }
            short.update(
                truncated=True,
                original_chars=len(msg["content"]),
                tail=msg["content"][-cap // 4 :],
                hint="请用 inspect_logs 加 keyword 检索",
            )
            msg = {
                **msg,
                "content": json.dumps(
                    {"ok": obj.get("ok"), "data": short}, ensure_ascii=False
                ),
            }
        result.append(msg)
    return result
