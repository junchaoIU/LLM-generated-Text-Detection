"""事务制品与任务索引；不反序列化任意 pickle。"""

import base64
import hashlib
import json
import math
import os
import random
import sqlite3
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .config import redact_message, reject_secrets


def json_safe(value):
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def canonical(value):
    return json.dumps(json_safe(value), sort_keys=True, ensure_ascii=False, allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(canonical(value), encoding="utf-8")
    os.replace(temporary, path)


def write_jsonl(path, rows):
    """先完成临时产物，再原子替换，截断输出不会被视为有效缓存。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(canonical(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def capture_rng():
    state = {"python": random.getstate(), "numpy": json_safe(np.random.get_state())}
    torch = sys.modules.get("torch")
    if torch is not None:
        state["torch"] = base64.b64encode(torch.get_rng_state().numpy().tobytes()).decode()
        if torch.cuda.is_available():
            state["cuda"] = [
                base64.b64encode(s.cpu().numpy().tobytes()).decode()
                for s in torch.cuda.get_rng_state_all()
            ]
    return json_safe(state)


def restore_rng(state):
    def tuples(value):
        return tuple(tuples(v) for v in value) if isinstance(value, list) else value

    random.setstate(tuples(state["python"]))
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    if "torch" in state:
        import torch

        decode = lambda s: torch.from_numpy(
            np.frombuffer(base64.b64decode(s), dtype=np.uint8).copy()
        )
        torch.set_rng_state(decode(state["torch"]))
        if state.get("cuda"):
            if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
                raise ValueError("恢复 RNG 的 CUDA 设备数量不一致")
            torch.cuda.set_rng_state_all([decode(s) for s in state["cuda"]])


class ArtifactStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, state TEXT, detail TEXT, updated REAL)"
            )
            db.execute("CREATE TABLE IF NOT EXISTS checkpoints (id TEXT PRIMARY KEY, payload TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS web_runs (id TEXT PRIMARY KEY, payload TEXT)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, task TEXT, message TEXT, created REAL)"
            )

    @contextmanager
    def connection(self):
        db = sqlite3.connect(str(self.root / "tasks.sqlite"), timeout=30)
        db.execute("PRAGMA busy_timeout=30000")
        try:
            with db:
                yield db
        finally:
            db.close()

    def update(self, task, state, detail=None):
        if state not in ("pending", "running", "pass", "fail", "needs_setup", "cancelled"):
            raise ValueError("未知任务状态")
        with self.connection() as db:
            db.execute(
                "INSERT OR REPLACE INTO tasks VALUES (?,?,?,?)",
                (task, state, canonical(detail or {}), time.time()),
            )
        self.event(task, state)

    def get(self, task):
        with self.connection() as db:
            row = db.execute(
                "SELECT state,detail,updated FROM tasks WHERE id=?", (task,)
            ).fetchone()
        return (
            None
            if row is None
            else {"state": row[0], "detail": json.loads(row[1]), "updated": row[2]}
        )

    def tasks(self):
        with self.connection() as db:
            rows = db.execute(
                "SELECT id,state,detail,updated FROM tasks ORDER BY updated"
            ).fetchall()
        return [
            {"id": r[0], "state": r[1], "detail": json.loads(r[2]), "updated": r[3]} for r in rows
        ]

    def event(self, task, message):
        with self.connection() as db:
            db.execute(
                "INSERT INTO events(task,message,created) VALUES (?,?,?)",
                (task, redact_message(message), time.time()),
            )

    def events(self, after=0):
        with self.connection() as db:
            rows = db.execute(
                "SELECT id,task,message,created FROM events WHERE id>? ORDER BY id LIMIT 500",
                (after,),
            ).fetchall()
        return [{"id": r[0], "task": r[1], "message": r[2], "created": r[3]} for r in rows]

    def save_run(self, job):
        reject_secrets(job)
        payload = dict(job)
        payload["checksum"] = fingerprint(payload)
        with self.connection() as db:
            db.execute(
                "INSERT OR REPLACE INTO web_runs VALUES (?,?)", (job["id"], canonical(payload))
            )

    def load_runs(self):
        with self.connection() as db:
            rows = db.execute("SELECT id,payload FROM web_runs ORDER BY rowid").fetchall()
        result = []
        for job_id, encoded in rows:
            payload = json.loads(encoded)
            checksum = payload.pop("checksum", None)
            if checksum != fingerprint(payload) or payload.get("id") != job_id:
                raise ValueError("持久任务历史完整性验证失败")
            reject_secrets(payload)
            result.append(payload)
        return result

    def checkpoint(self, task):
        with self.connection() as db:
            row = db.execute("SELECT payload FROM checkpoints WHERE id=?", (task,)).fetchone()
        if row is None:
            return None
        value = json.loads(row[0])
        checksum = value.pop("checksum", None)
        if checksum != fingerprint(value):
            raise ValueError("检查点完整性验证失败")
        return value

    def commit_batch(self, task, rows, offset, rng, extra=None):
        reject_secrets(rows)
        reject_secrets(extra or {})
        with self.connection() as db:
            previous = db.execute("SELECT payload FROM checkpoints WHERE id=?", (task,)).fetchone()
            old = json.loads(previous[0]) if previous else {"rows": [], "offset": 0}
            if previous:
                checksum = old.pop("checksum", None)
                if checksum != fingerprint(old):
                    raise ValueError("检查点完整性验证失败，不能追加损坏产物")
            if type(offset) is not int or offset < 0 or len(old["rows"]) != old["offset"]:
                raise ValueError("检查点偏移与已保存行数不一致")
            if old["offset"] + len(rows) != offset:
                raise ValueError("检查点偏移不连续")
            payload = {
                "rows": old["rows"] + rows,
                "offset": offset,
                "rng": rng,
                "extra": extra or {},
            }
            payload["checksum"] = fingerprint(payload)
            db.execute(
                "INSERT OR REPLACE INTO checkpoints VALUES (?,?)", (task, canonical(payload))
            )

    def publish_scores(self, task):
        payload = self.checkpoint(task)
        path = self.root / task / "scores.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name("scores.jsonl.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for row in payload["rows"] if payload else []:
                stream.write(canonical(row) + "\n")
        os.replace(temporary, path)
        return str(path)
