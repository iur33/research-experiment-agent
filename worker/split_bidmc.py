"""BIDMC 数据集受试者级防泄漏切分脚本。

BIDMC 包含 53 条 8 分钟生理信号记录，实际对应 46 名独立受试者（以每份 `bidmc_XX_Fix.txt`
中的 `MIMIC II matched wdb ID` 标识）。直接按记录编号切分会将同一受试者拆进不同集合；
本脚本先按真实受试者整组归并，再用固定种子生成 `train / val / test` 清单并固化至
`data/splits/split_v1.json`。

用法：
    python worker/split_bidmc.py
    python worker/split_bidmc.py --seed 42 --val-subjects 7 --test-subjects 7
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exp_agent.config import load_config

EXPECTED_NUM_RECORDS = 53
EXPECTED_NUM_SUBJECTS = 46


def parse_fix_file(fix_path: Path) -> dict[str, Any]:
    """解析单份 `bidmc_XX_Fix.txt`，提取真实受试者 ID 与基础元数据。"""
    # 1. 按 "Key: Value" 逐行拆解元数据，键名统一转小写避免大小写差异
    record_id = fix_path.name.replace("_Fix.txt", "")
    fields: dict[str, str] = {}
    for raw_line in fix_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" not in raw_line:
            continue
        key, value = raw_line.split(":", 1)
        fields[key.strip().lower()] = value.strip()

    # 2. 提取真实病人 ID（缺失时直接报错，防止静默退化成按文件编号切分）
    subject_id = fields.get("mimic ii matched wdb id", "")
    if not subject_id:
        raise ValueError(f"{fix_path} 缺少受试者字段 'MIMIC II matched wdb ID'")

    def _parse_hz(text: str) -> float | None:
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)", text)
        return float(m.group(1)) if m else None

    return {
        "record_id": record_id,
        "subject_id": subject_id,
        "signals_fs_hz": _parse_hz(fields.get("signals sampling frequency", "")),
        "numerics_fs_hz": _parse_hz(fields.get("numerics sampling frequency", "")),
    }


def _read_csv_header(csv_path: Path) -> list[str]:
    """仅读取 CSV 第 1 行表头并去除列名前后空格（不加载整份波形，速度快）。"""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        row = next(reader, [])
    return [col.strip() for col in row]


def inspect_raw_records(raw_dir: Path, verify_csv_headers: bool = True) -> list[dict[str, Any]]:
    """扫描全部 `bidmc_*_Fix.txt`，并可选核验对应 Signals / Numerics CSV 是否含 PLETH 与 HR 列。"""
    fix_files = sorted(raw_dir.glob("bidmc_*_Fix.txt"))
    if not fix_files:
        raise FileNotFoundError(f"在 {raw_dir} 下未找到任何 bidmc_*_Fix.txt 文件")

    records: list[dict[str, Any]] = []
    for fix_path in fix_files:
        meta = parse_fix_file(fix_path)
        rec_id = meta["record_id"]

        # 核对配套的两个 CSV 确实存在且包含关键列名，提前暴露坏数据
        if verify_csv_headers:
            sig_path = raw_dir / f"{rec_id}_Signals.csv"
            num_path = raw_dir / f"{rec_id}_Numerics.csv"
            if not sig_path.exists() or not num_path.exists():
                raise FileNotFoundError(f"{rec_id} 缺少 Signals.csv 或 Numerics.csv")
            sig_cols = _read_csv_header(sig_path)
            num_cols = _read_csv_header(num_path)
            if "PLETH" not in sig_cols:
                raise ValueError(f"{sig_path.name} 缺少 PLETH 列：{sig_cols}")
            if "HR" not in num_cols:
                raise ValueError(f"{num_path.name} 缺少 HR 列：{num_cols}")
            meta["signals_columns"] = sig_cols
            meta["numerics_columns"] = num_cols
        records.append(meta)
    return records


def build_split_manifest(
    records: list[dict[str, Any]],
    seed: int = 42,
    val_subjects: int = 7,
    test_subjects: int = 7,
) -> dict[str, Any]:
    """按 `subject_id` 整组聚合后，以固定种子生成确定性的 train / val / test 切分清单。"""
    # 1. 先按真实受试者 ID 归并记录（保证多记录病人整捆绑定，绝不拆散）
    subject_to_records: dict[str, list[str]] = {}
    for rec in records:
        subject_to_records.setdefault(rec["subject_id"], []).append(rec["record_id"])

    for rec_list in subject_to_records.values():
        rec_list.sort()

    # 2. 用固定随机种子打乱独立受试者列表，按人数划出 test / val / train
    all_subjects = sorted(subject_to_records.keys())
    if len(all_subjects) <= val_subjects + test_subjects:
        raise ValueError(
            f"独立受试者总数（{len(all_subjects)}）不足以切分 "
            f"val={val_subjects}, test={test_subjects}"
        )

    shuffled = list(all_subjects)
    random.Random(seed).shuffle(shuffled)

    test_set = sorted(shuffled[:test_subjects])
    val_set = sorted(shuffled[test_subjects : test_subjects + val_subjects])
    train_set = sorted(shuffled[test_subjects + val_subjects :])

    split_subjects = {
        "train": train_set,
        "val": val_set,
        "test": test_set,
    }
    subject_to_split = {
        sid: split_name
        for split_name, sids in split_subjects.items()
        for sid in sids
    }

    # 3. 组装按分区索引的 `splits` 花名册（供 dataset.py 直接按分区读 CSV）
    splits_payload: dict[str, dict[str, Any]] = {}
    for split_name, sids in split_subjects.items():
        split_recs = sorted(
            rec_id for sid in sids for rec_id in subject_to_records[sid]
        )
        splits_payload[split_name] = {
            "num_subjects": len(sids),
            "num_records": len(split_recs),
            "subjects": sids,
            "records": split_recs,
        }

    # 4. 组装按记录编号索引的 `records_meta` 档案卡（供校验和后续误差诊断反查）
    records_meta: dict[str, dict[str, Any]] = {}
    for rec in sorted(records, key=lambda item: item["record_id"]):
        entry = dict(rec)
        entry["split"] = subject_to_split[rec["subject_id"]]
        records_meta[rec["record_id"]] = entry

    # 5. 拼装完整清单并执行防泄漏自检，通过后才返回
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "dataset": "BIDMC PPG and Respiration Dataset (v1.0.0)",
        "source_url": "https://physionet.org/content/bidmc/1.0.0/",
        "split_strategy": "subject_wise_by_mimic_ii_matched_wdb_id",
        "seed": seed,
        "num_records": len(records),
        "num_subjects": len(all_subjects),
        "splits": splits_payload,
        "records_meta": records_meta,
    }
    validate_split_manifest(manifest)
    return manifest


def validate_split_manifest(manifest: dict[str, Any]) -> None:
    """校验切分清单不变量：受试者零重叠、记录零重叠、元数据完全一致。"""
    splits = manifest["splits"]
    records_meta = manifest["records_meta"]

    seen_subjects: dict[str, str] = {}
    seen_records: dict[str, str] = {}

    # 逐分区检查：无重复、无空分区、三组间受试者与记录交集均为空
    for split_name in ("train", "val", "test"):
        if split_name not in splits:
            raise ValueError(f"缺少分区：{split_name}")
        block = splits[split_name]
        subjects = block["subjects"]
        records = block["records"]

        if len(subjects) != len(set(subjects)) or len(subjects) != block["num_subjects"]:
            raise ValueError(f"{split_name} 分区受试者列表存在重复或数量不匹配")
        if len(records) != len(set(records)) or len(records) != block["num_records"]:
            raise ValueError(f"{split_name} 分区记录列表存在重复或数量不匹配")
        if not subjects or not records:
            raise ValueError(f"{split_name} 分区为空")

        for sid in subjects:
            if sid in seen_subjects:
                raise ValueError(
                    f"检测到受试者泄漏：{sid} 同时出现在 {seen_subjects[sid]} 与 {split_name}"
                )
            seen_subjects[sid] = split_name

        for rec_id in records:
            if rec_id in seen_records:
                raise ValueError(
                    f"检测到记录泄漏：{rec_id} 同时出现在 {seen_records[rec_id]} 与 {split_name}"
                )
            seen_records[rec_id] = split_name
            meta = records_meta.get(rec_id)
            if meta is None:
                raise ValueError(f"records_meta 缺少记录 {rec_id}")
            if meta["split"] != split_name:
                raise ValueError(f"记录 {rec_id} 在 records_meta 中的分区归属不一致")
            if seen_subjects.get(meta["subject_id"]) != split_name:
                raise ValueError(
                    f"记录 {rec_id} 所属受试者 {meta['subject_id']} 未分配到 {split_name}"
                )

    # 核对总记录数与总受试者数是否全覆盖、无遗漏
    if len(seen_records) != manifest["num_records"] or len(seen_records) != len(records_meta):
        raise ValueError("各分区记录总数与 records_meta 不一致")
    if len(seen_subjects) != manifest["num_subjects"]:
        raise ValueError("各分区独立受试者总数不一致")


def load_split_manifest(path: Path | None = None) -> dict[str, Any]:
    """加载并校验已固化的切分清单 JSON。"""
    if path is None:
        path = load_config().data_splits_dir / "split_v1.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    validate_split_manifest(manifest)
    return manifest


def alias_subjects(records):
    """Preserve sorted subject order for seed-based splits. Aliases remain linkable."""
    ids = sorted({row["subject_id"] for row in records})
    aliases = {sid: f"participant_{i:03d}" for i, sid in enumerate(ids, 1)}
    return [dict(row, subject_id=aliases[row["subject_id"]]) for row in records]


def main() -> int:
    # 1. 解析命令行参数与默认路径
    parser = argparse.ArgumentParser(description="生成 BIDMC 受试者级防泄漏切分清单。")
    parser.add_argument("--seed", type=int, default=42, help="固定随机种子。")
    parser.add_argument("--val-subjects", type=int, default=7, help="验证集受试者人数。")
    parser.add_argument("--test-subjects", type=int, default=7, help="测试集受试者人数。")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出 JSON 路径（默认 data/splits/split_v1.json）。",
    )
    args = parser.parse_args()

    cfg = load_config()
    output_path = args.output or (cfg.data_splits_dir / "split_v1.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 2. 扫描原始数据、生成切分清单并落盘 JSON
    records = inspect_raw_records(cfg.data_raw_dir, verify_csv_headers=True)
    manifest = build_split_manifest(
        alias_subjects(records),
        seed=args.seed,
        val_subjects=args.val_subjects,
        test_subjects=args.test_subjects,
    )
    output_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # 3. 打印分区人数与记录数汇总
    print(
        f"切分清单已生成：{output_path} | 总记录={manifest['num_records']} "
        f"独立受试者={manifest['num_subjects']} seed={args.seed}"
    )
    for split_name in ("train", "val", "test"):
        b = manifest["splits"][split_name]
        print(
            f"  - {split_name:<5}：{b['num_subjects']:>2} 名受试者，{b['num_records']:>2} 条记录"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
