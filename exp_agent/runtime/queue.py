"""单服务进程、单消费线程。审批记录和排队状态与会话共用 SQLite 文件。"""

import sqlite3
from contextlib import closing
from threading import Event, Thread
from uuid import uuid4


class JobQueue:
    def __init__(self, path, execute):
        self.path = path
        self.execute = execute
        self.stop = Event()
        self.worker = Thread(target=self.serve, daemon=True)
        with closing(self.connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS requests(
                id TEXT PRIMARY KEY,goal TEXT,budget INTEGER,state TEXT,reason TEXT)""")

    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def submit(self, goal, budget):
        sid = "api_" + uuid4().hex
        state = "WAITING_APPROVAL" if budget > 5 else "QUEUED"
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO requests VALUES(?,?,?,?,NULL)", (sid, goal, budget, state)
            )
        return self.get(sid)

    def get(self, sid):
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM requests WHERE id=?", (sid,)).fetchone()
            return dict(row) if row else None

    def change(self, sid, old, new, reason=None):
        # 仅允许一个请求赢得本次状态转换，拒绝重复审批。
        with closing(self.connect()) as db, db:
            return (
                db.execute(
                    "UPDATE requests SET state=?,reason=? WHERE id=? AND state=?",
                    (new, reason, sid, old),
                ).rowcount
                == 1
            )

    def step(self):
        with closing(self.connect()) as db:
            item = db.execute(
                "SELECT * FROM requests WHERE state='QUEUED' ORDER BY rowid LIMIT 1"
            ).fetchone()
        if not item or not self.change(item["id"], "QUEUED", "RUNNING"):
            return False
        try:
            success = self.execute(dict(item)) == 0
            self.change(item["id"], "RUNNING", "COMPLETED" if success else "FAILED")
        except Exception as exc:  # noqa: BLE001 - 单任务故障不终止消费线程
            self.change(item["id"], "RUNNING", "FAILED", type(exc).__name__)
        return True

    def serve(self):
        # 服务进程非正常退出后优先对账已有会话，审批中的请求保持原状。
        with closing(self.connect()) as db, db:
            db.execute("UPDATE requests SET state='QUEUED' WHERE state='RUNNING'")
        while not self.stop.is_set():
            if not self.step():
                self.stop.wait(0.25)
