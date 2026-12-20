"""S1-B 训练产物契约、`--resume` 断点续训与独立测试集评估冒烟测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from worker import eval_test, train_ppg_hr
from worker.split_bidmc import build_split_manifest, inspect_raw_records


def _write_synthetic_bidmc(raw_dir: Path) -> Path:
    """构造 6 条 24 秒合成 BIDMC 数据（含列顺序变化与单点 NaN HR），确保测试脱离大数据集也能快速运行。"""
    raw_dir.mkdir(parents=True, exist_ok=True)
    fs = 125
    duration_sec = 24
    t_sig = np.arange(duration_sec * fs + 1) / fs
    t_num = np.arange(duration_sec + 1)

    specs = [
        ("bidmc_01", "s001", 72.0, True),   # 标准列顺序
        ("bidmc_02", "s002", 84.0, False),  # 交换列顺序（验证按列名读取）
        ("bidmc_03", "s003", 96.0, True),
        ("bidmc_04", "s004", 66.0, False),
        ("bidmc_05", "s005", 90.0, True),
        ("bidmc_06", "s006", 78.0, False),
    ]

    for rec_id, sid, hr_bpm, standard_order in specs:
        (raw_dir / f"{rec_id}_Fix.txt").write_text(
            f"{rec_id}\n"
            "Signals sampling frequency: 125 Hz\n"
            "Numerics sampling frequency: 1 Hz\n"
            f"MIMIC II matched wdb ID: {sid}\n",
            encoding="utf-8",
        )
        freq_hz = hr_bpm / 60.0
        pleth = 0.5 + 0.3 * np.sin(2.0 * np.pi * freq_hz * t_sig)
        resp = 0.2 * np.sin(2.0 * np.pi * 0.25 * t_sig)

        if standard_order:
            sig_lines = ["Time [s], RESP, PLETH"]
            for ti, ri, pi in zip(t_sig, resp, pleth):
                sig_lines.append(f"{ti:.3f},{ri:.5f},{pi:.5f}")
        else:
            sig_lines = ["Time [s], PLETH, RESP"]
            for ti, ri, pi in zip(t_sig, resp, pleth):
                sig_lines.append(f"{ti:.3f},{pi:.5f},{ri:.5f}")
        (raw_dir / f"{rec_id}_Signals.csv").write_text(
            "\n".join(sig_lines) + "\n", encoding="utf-8"
        )

        num_lines = ["Time [s], HR, PULSE, RESP, SpO2"]
        for ti in t_num:
            # 在 bidmc_01 中注入 1 个 NaN 心率点，验证滑窗自动过滤逻辑
            hr_val = "NaN" if (rec_id == "bidmc_01" and ti == 2) else f"{hr_bpm:.1f}"
            num_lines.append(f"{ti},{hr_val},{hr_bpm:.1f},16,98")
        (raw_dir / f"{rec_id}_Numerics.csv").write_text(
            "\n".join(num_lines) + "\n", encoding="utf-8"
        )

    records = inspect_raw_records(raw_dir, verify_csv_headers=True)
    manifest = build_split_manifest(records, seed=42, val_subjects=1, test_subjects=1)
    split_file = raw_dir.parent / "split_smoke.json"
    split_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return split_file


def test_train_artifacts_resume_and_locked_test_eval(tmp_path: Path) -> None:
    """端到端校验：5 类落盘产物、验证集受试者隔离、`--resume` 续训衔接及独立 test 评估。"""
    raw_dir = tmp_path / "raw"
    split_file = _write_synthetic_bidmc(raw_dir)
    manifest = json.loads(split_file.read_text(encoding="utf-8"))
    val_subjects = set(manifest["splits"]["val"]["subjects"])
    test_subjects = set(manifest["splits"]["test"]["subjects"])

    run_dir = tmp_path / "runs" / "smoke_01"

    # 阶段 1：启用带通滤波训练 2 个 epoch
    rc1 = train_ppg_hr.main(
        [
            "--run-id", "smoke_01",
            "--epochs", "2",
            "--batch-size", "4",
            "--hidden-channels", "8",
            "--checkpoint-every", "1",
            "--filter-ppg",
            "--device", "cpu",
            "--raw-dir", str(raw_dir),
            "--split-file", str(split_file),
            "--output-dir", str(run_dir),
        ]
    )
    assert rc1 == 0

    for rel in (
        "config.json",
        "metrics.json",
        "subject_errors.json",
        "train.log",
        "checkpoints/latest.pt",
        "checkpoints/best.pt",
    ):
        assert (run_dir / rel).exists(), f"缺少预期产物：{rel}"

    m1 = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert m1["status"] == "succeeded"
    assert m1["epochs_completed"] == 2
    assert m1["resumed_from_epoch"] is None
    assert [h["epoch"] for h in m1["history"]] == [1, 2]

    # 校验 subject_errors.json 严格只包含 val 受试者（严禁出现 test 受试者）
    se1 = json.loads((run_dir / "subject_errors.json").read_text(encoding="utf-8"))
    assert se1["split"] == "val"
    reported_subjects = {row["subject_id"] for row in se1["subjects"]}
    assert reported_subjects == val_subjects
    assert reported_subjects.isdisjoint(test_subjects)

    # 阶段 2：开启 --resume 续训至第 4 轮，确认从 epoch 2 衔接至 3、4
    rc2 = train_ppg_hr.main(
        [
            "--run-id", "smoke_01",
            "--epochs", "4",
            "--batch-size", "4",
            "--hidden-channels", "8",
            "--checkpoint-every", "1",
            "--filter-ppg",
            "--resume",
            "--device", "cpu",
            "--raw-dir", str(raw_dir),
            "--split-file", str(split_file),
            "--output-dir", str(run_dir),
        ]
    )
    assert rc2 == 0

    m2 = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert m2["epochs_completed"] == 4
    assert m2["resumed_from_epoch"] == 2
    assert [h["epoch"] for h in m2["history"]] == [1, 2, 3, 4]
    log_text = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "从断点恢复" in log_text and "run_id=smoke_01" in log_text

    # 阶段 3：使用锁死的 eval_test.py 单独评估 test 分区
    rc3 = eval_test.main(
        [
            "--run-id", "smoke_01",
            "--device", "cpu",
            "--raw-dir", str(raw_dir),
            "--split-file", str(split_file),
            "--run-dir", str(run_dir),
        ]
    )
    assert rc3 == 0
    tm = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    assert tm["split_evaluated"] == "test"
    assert {row["subject_id"] for row in tm["subjects"]} == test_subjects
