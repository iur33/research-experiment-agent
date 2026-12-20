"""用既有测试 Worker 启动真实子进程。仅模拟训练计算和故障。"""

import runpy
from pathlib import Path

from exp_agent.harness.tools import SyncSubprocessExecutor, build_default_tool_registry
from exp_agent.runtime.db import RuntimeDB
from exp_agent.runtime.recovery import ManagedExperimentRuntime
from exp_agent.runtime.runner_local import LocalSubprocessRunner


def probe(root, case, version):
    fixtures = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "tests/test_runtime_recovery.py")
    )
    cfg = fixtures["_make_test_config"](root)
    builder = fixtures["_make_mock_command_builder"](
        fixtures["_write_mock_train_worker"](cfg.project_root),
        crash_first_at_epoch=3 if case == "checkpoint" else 0,
        crash_no_ckpt=case == "no_checkpoint",
        diverge=case == "divergence",
    )
    db = RuntimeDB(cfg.db_path)
    if version == "v2":
        db.create_session(
            session_id="bench",
            goal="test",
            system_prompt="sys",
            model_id="mock",
            max_experiments=1,
            max_steps=5,
        )

    # 每次模拟重启都新建工具和运行时，保留磁盘内容。
    def dispatch():
        executor = SyncSubprocessExecutor(cfg.project_root)
        executor.build_command = lambda rid, args, path: builder(
            rid, args.model_dump(), path, False
        )
        runtime = None
        if version == "v2":
            runtime = ManagedExperimentRuntime(
                db=RuntimeDB(cfg.db_path),
                runner=LocalSubprocessRunner(cfg.project_root, cfg.experiments_dir),
                project_root=cfg.project_root,
                experiments_dir=cfg.experiments_dir,
                command_builder=builder,
                command_hint="mock_train_worker.py",
                poll_interval_sec=0.03,
            )
        reg, _ = build_default_tool_registry(
            cfg, 1, "bench", executor, managed_runtime=runtime, session_id="bench"
        )
        return reg.dispatch(
            "start_experiment",
            {"epochs": 4, "checkpoint_every": 2},
            tool_call_id="same",
        )

    result = dispatch()
    if case == "lost_reply":
        assert result.ok
        result = dispatch()
    logs = [
        line
        for p in cfg.experiments_dir.glob("*/train.log")
        for line in p.read_text().splitlines()
    ]
    return {
        "status": (result.data or {}).get("status"),
        "ok": result.ok,
        "error": result.error_type,
        "launches": len(logs),
        "resumed": sum("resume=True" in line for line in logs),
        "duplicate": max(0, len(logs) - 1) if case == "lost_reply" else 0,
    }
