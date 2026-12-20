"""独立目录逐次注入，同一场景交替版本顺序。每条原子保存。"""

import runpy
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from exp_agent.harness.tools import SyncSubprocessExecutor, build_default_tool_registry
from exp_agent.runtime.db import RuntimeDB
from exp_agent.runtime.recovery import ManagedExperimentRuntime
from exp_agent.runtime.runner_local import LocalSubprocessRunner

from .common import ROOT, read, save

CASES = ["normal", "lost_reply", "checkpoint", "no_checkpoint", "divergence"]


def one(fx, root, case, v, idx):
    cfg = fx["_make_test_config"](root)
    script = fx["_write_mock_train_worker"](cfg.project_root)
    # 在模拟Worker退出前写入故障时钟，按重启实际读到的续训起点计重算。
    script.write_text(
        script.read_text("utf8").replace(
            "        raise SystemExit(1)",
            "        (run_dir/'crash.txt').write_text(str(time.perf_counter()))\n        raise SystemExit(1)",
        ),
        encoding="utf8",
    )
    builder = fx["_make_mock_command_builder"](
        script,
        crash_first_at_epoch=3 if case == "checkpoint" else 0,
        crash_no_ckpt=case == "no_checkpoint",
        diverge=case == "divergence",
        sleep_sec=0.03,
    )
    if v == 2:
        RuntimeDB(cfg.db_path).create_session(
            session_id="bench",
            goal="test",
            system_prompt="sys",
            model_id="mock",
            max_experiments=1,
            max_steps=5,
        )

    def submit():
        exe = SyncSubprocessExecutor(cfg.project_root)
        exe.build_command = lambda rid, args, path: builder(
            rid, args.model_dump(), path, False
        )
        runtime = None
        if v == 2:
            runtime = ManagedExperimentRuntime(
                db=RuntimeDB(cfg.db_path),
                runner=LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir),
                project_root=cfg.project_root,
                experiments_dir=cfg.experiments_dir,
                poll_interval_sec=0.03,
                command_builder=builder,
                command_hint="mock_train_worker.py",
            )
        reg, _ = build_default_tool_registry(
            cfg, 1, "bench", exe, managed_runtime=runtime, session_id="bench"
        )
        return reg.dispatch(
            "start_experiment",
            {"epochs": 4, "checkpoint_every": 2},
            tool_call_id="same",
        )

    t = time.perf_counter()
    res = submit()
    restart = None
    if case == "lost_reply":
        assert res.ok
        restart = time.perf_counter()
        res = submit()
    end = time.perf_counter()
    dirs = list(cfg.experiments_dir.iterdir())
    if case == "checkpoint":
        restart = float((dirs[0] / "crash.txt").read_text())
    starts = sum(fx["_read_launch_count"](d) for d in dirs)
    metrics = [read(d / "metrics.json") for d in dirs if (d / "metrics.json").exists()]
    status = (res.data or {}).get("status")
    valid = status == "succeeded" and any(
        m["status"] == "succeeded"
        and m["epochs_completed"] == 4
        and m["run_id"] == res.data.get("run_id")
        for m in metrics
    )
    resumed = next(
        (m["resumed_from_epoch"] for m in metrics if m.get("resumed_from_epoch")), None
    )
    used = len(dirs) if v == 1 else RuntimeDB(cfg.db_path).count_session_jobs("bench")
    expected = case in ("normal", "lost_reply", "checkpoint")
    return {
        "case": case,
        "v": v,
        "index": idx,
        "starts": starts,
        "jobs": used,
        "status": status,
        "valid": valid,
        "duplicate": starts - 1 if case == "lost_reply" else 0,
        "epoch": resumed,
        "recomputed": (3 - resumed if resumed else 0)
        if case == "checkpoint"
        else (starts - 1) * 4
        if case == "lost_reply"
        else 0,
        "false_success": status == "succeeded" and (not expected or not valid),
        "elapsed_ms": round((end - t) * 1000, 3),
        "recover_ms": round((end - restart) * 1000, 3) if valid and restart else None,
    }


if __name__ == "__main__":
    fx = runpy.run_path(str(Path("tests/test_runtime_recovery.py").resolve()))
    for i in range(20):
        for case in CASES:
            for v in [1, 2] if i % 2 == 0 else [2, 1]:
                out = ROOT / "faults" / f"{case}_{v}_{i}.json"
                if out.exists():
                    continue
                with TemporaryDirectory() as tmp:
                    save(out, one(fx, Path(tmp), case, v, i))
        print(i + 1, flush=True)
