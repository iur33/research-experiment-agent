"""仅面向可信本机的单进程控制面，禁止对公网开放。"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from exp_agent.cli import build_parser, resume_command, run_command
from exp_agent.config import load_config
from exp_agent.runtime.db import RuntimeDB
from exp_agent.runtime.queue import JobQueue


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    goal: str = Field(min_length=1, max_length=2000)
    budget: int = Field(default=3, ge=1, le=12)


def create_app(cfg=None, executor=None):
    cfg = cfg or load_config()

    def execute(item):
        sid = item["id"]
        existing = RuntimeDB(cfg.db_path).get_session(sid)
        parser = build_parser()
        if existing:
            return resume_command(
                parser.parse_args(["resume", "--session-id", sid, "--quiet"]), cfg
            )
        return run_command(
            parser.parse_args(
                [
                    "run",
                    "--session-id",
                    sid,
                    "--goal=" + item["goal"],
                    "--max-experiments",
                    str(item["budget"]),
                    "--max-steps",
                    str(max(20, 4 * item["budget"])),
                    "--quiet",
                ]
            ),
            cfg,
        )

    @asynccontextmanager
    async def lifespan(app):
        cfg.ensure_runtime_dirs()
        app.state.db = RuntimeDB(cfg.db_path)
        queue = app.state.queue = JobQueue(cfg.db_path, executor or execute)
        queue.worker.start()
        try:
            yield
        finally:
            queue.stop.set()
            queue.worker.join()

    app = FastAPI(lifespan=lifespan)

    @app.post("/sessions", status_code=202)
    def submit(req: Request):
        return app.state.queue.submit(req.goal, req.budget)

    @app.get("/sessions/{sid}")
    def status(sid: str):
        item = app.state.queue.get(sid)
        if not item:
            raise HTTPException(404, "未知请求")
        session = app.state.db.get_session(sid)
        if session:
            item.update(
                step=session.current_step,
                answer=session.final_answer,
                jobs=[
                    {"run_id": j.run_id, "status": j.status.value}
                    for j in app.state.db.list_session_jobs(sid)
                ],
            )
        return item

    @app.post("/sessions/{sid}/{action}")
    def decide(sid: str, action: str):
        item = status(sid)
        if action == "resume" and item["state"] == "FAILED":
            old, new = "FAILED", "QUEUED"
            session = app.state.db.get_session(sid)
            if session and session.is_terminal:
                raise HTTPException(409, "已终结会话不可重放")
        elif action in ("approve", "reject"):
            old, new = (
                "WAITING_APPROVAL",
                "QUEUED" if action == "approve" else "REJECTED",
            )
        else:
            raise HTTPException(409, "操作不适用")
        if not app.state.queue.change(sid, old, new):
            raise HTTPException(409, "状态已变化")
        return status(sid)

    return app


app = create_app()
