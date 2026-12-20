"""将模型草稿与可发布成绩分开，验证失败时不发布草稿。"""

import json
import math

from exp_agent.harness.schemas import validate_safe_run_id


def repeated(messages):
    batches = []
    for m in messages:
        if m.get("tool_calls"):
            batch = []
            for c in m["tool_calls"]:
                f = c["function"]
                try:
                    args = json.loads(f["arguments"])
                except ValueError:
                    args = f["arguments"]
                batch.append((f["name"], json.dumps(args, sort_keys=True)))
            batches.append(batch)
    return len(batches) >= 3 and batches[-1] == batches[-2] == batches[-3]


def facts(root, rid):
    root = root.resolve()
    path = root / validate_safe_run_id(rid)
    file = path / "metrics.json"
    if file.resolve().parent != path or path.resolve().parent != root.resolve():
        raise ValueError("实验路径越界")
    m = json.loads(file.read_text("utf8"))
    if (
        m["run_id"] != rid
        or m["split_evaluated"] != "val"
        or m["status"] != "succeeded"
    ):
        raise ValueError("实验身份、分区或状态不匹配")
    if type(m["best_epoch"]) is not int or not 1 <= m["best_epoch"] <= 30:
        raise ValueError("最佳轮数无效")
    for k in ("best_val_mae", "best_val_rmse"):
        if type(m[k]) not in (int, float) or not math.isfinite(m[k]) or m[k] < 0:
            raise ValueError("无效指标")
    return m


def publish(root, runs):
    # 不从自由文本中提取数字。重建可核验的排名，缺失、失败与损坏单列。
    rows = []
    rejected = []
    for rid in dict.fromkeys(runs):
        try:
            m = facts(root, rid)
            rows.append((m["best_val_mae"], rid, m["best_val_rmse"], m["best_epoch"]))
        except (ValueError, KeyError, TypeError, OSError):
            rejected.append(rid)
    lines = ["验证结果（bpm，按 MAE 升序）"]
    for mae, rid, rmse, epoch in sorted(rows):
        lines.append(f"{rid}  epoch={epoch}  MAE={mae:.4f}  RMSE={rmse:.4f}")
    if rejected:
        lines.append(f"未通过核验的实验数 {len(rejected)}")
    if rows:
        lines.append("推荐 " + min(rows)[1])
    else:
        lines.append("没有可核验的成功实验")
    return bool(rows), "\n".join(lines)
