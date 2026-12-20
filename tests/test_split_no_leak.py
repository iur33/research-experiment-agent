"""BIDMC 受试者级切分防泄漏自动化测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from worker.split_bidmc import (
    EXPECTED_NUM_RECORDS,
    EXPECTED_NUM_SUBJECTS,
    alias_subjects,
    build_split_manifest,
    inspect_raw_records,
    load_split_manifest,
    validate_split_manifest,
)


def test_build_split_keeps_multi_record_subject_together(tmp_path: Path) -> None:
    """使用合成多记录样本验证：同一受试者的多条记录绝不会被拆散到不同分区。"""
    synthetic_rows = [
        ("bidmc_01", "s100"),
        ("bidmc_02", "s100"),
        ("bidmc_03", "s100"),
        ("bidmc_04", "s101"),
        ("bidmc_05", "s102"),
        ("bidmc_06", "s103"),
        ("bidmc_07", "s104"),
        ("bidmc_08", "s105"),
    ]
    for rec_id, sid in synthetic_rows:
        (tmp_path / f"{rec_id}_Fix.txt").write_text(
            f"{rec_id}\n"
            "Signals sampling frequency: 125 Hz\n"
            "Numerics sampling frequency: 1 Hz\n"
            f"MIMIC II matched wdb ID: {sid}\n",
            encoding="utf-8",
        )

    records = inspect_raw_records(tmp_path, verify_csv_headers=False)
    manifest = build_split_manifest(records, seed=7, val_subjects=1, test_subjects=1)

    s100_splits = {
        manifest["records_meta"][rid]["split"]
        for rid in ("bidmc_01", "bidmc_02", "bidmc_03")
    }
    assert len(s100_splits) == 1


def test_parse_fails_when_subject_id_missing(tmp_path: Path) -> None:
    """当 Fix.txt 缺失真实受试者 ID 时必须显式报错，而不是静默退化。"""
    (tmp_path / "bidmc_99_Fix.txt").write_text("bidmc_99\nAge: 50\n", encoding="utf-8")
    with pytest.raises(ValueError, match="MIMIC II matched wdb ID"):
        inspect_raw_records(tmp_path, verify_csv_headers=False)


def test_full_size_synthetic_split(tmp_path):
    import json

    ids = list(range(46)) + [0, 0, 0, 1, 1, 1, 2]
    rows = [
        {"record_id": f"r{i:02d}", "subject_id": f"source_{n:02d}"}
        for i, n in enumerate(ids)
    ]
    original = build_split_manifest(rows)
    clean = build_split_manifest(alias_subjects(rows))
    assert all(row["subject_id"] not in json.dumps(clean) for row in rows)
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(json.dumps(clean), encoding="utf8")
    for name in ("train", "val", "test"):
        assert original["splits"][name]["records"] == clean["splits"][name]["records"]

    manifest = load_split_manifest(manifest_path)
    validate_split_manifest(manifest)

    assert manifest["num_records"] == EXPECTED_NUM_RECORDS
    assert manifest["num_subjects"] == EXPECTED_NUM_SUBJECTS

    train_s = set(manifest["splits"]["train"]["subjects"])
    val_s = set(manifest["splits"]["val"]["subjects"])
    test_s = set(manifest["splits"]["test"]["subjects"])
    assert train_s.isdisjoint(val_s)
    assert train_s.isdisjoint(test_s)
    assert val_s.isdisjoint(test_s)
