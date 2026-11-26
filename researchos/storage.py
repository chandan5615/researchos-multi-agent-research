"""Small SQLite store for local documents and research history."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class ResearchStore:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.upload_dir = data_dir / "uploads"
        self.report_dir = data_dir / "reports"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.database = data_dir / "researchos.sqlite3"
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    page_count INTEGER,
                    pages_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS documents_session ON documents(session_id, created_at);
                CREATE TABLE IF NOT EXISTS research (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    status TEXT NOT NULL,
                    trace_json TEXT NOT NULL,
                    result_json TEXT,
                    feedback INTEGER,
                    feedback_note TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS research_session ON research(session_id, created_at DESC);
                """
            )

    def add_document(self, session_id: str, document: dict[str, Any]) -> dict[str, Any]:
        now = _now()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO documents (id, session_id, filename, file_type, stored_path, file_hash, page_count, pages_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    document["id"], session_id, document["filename"], document["file_type"],
                    document["stored_path"], document["file_hash"], document.get("page_count"),
                    json.dumps(document["pages"], ensure_ascii=False), now,
                ),
            )
        return {key: document[key] for key in ("id", "filename", "file_type", "page_count")} | {"created_at": now}

    def list_documents(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, filename, file_type, page_count, created_at FROM documents WHERE session_id = ? ORDER BY created_at DESC",
                (session_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def load_documents(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, filename, file_type, page_count, pages_json FROM documents WHERE session_id = ? ORDER BY created_at",
                (session_id,),
            ).fetchall()
        return [{**dict(row), "pages": json.loads(row["pages_json"])} for row in rows]

    def delete_document(self, session_id: str, identifier: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT stored_path FROM documents WHERE id = ? AND session_id = ?",
                (identifier, session_id),
            ).fetchone()
            if not row:
                return None
            connection.execute("DELETE FROM documents WHERE id = ? AND session_id = ?", (identifier, session_id))
        return str(row["stored_path"])

    def create_research(self, session_id: str, question: str) -> str:
        identifier, now = uuid.uuid4().hex, _now()
        trace = [{"agent": "Planner Agent", "status": "running", "detail": "Breaking the question into focused research tasks."}]
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO research (id, session_id, question, status, trace_json, created_at, updated_at) VALUES (?, ?, ?, 'running', ?, ?, ?)",
                (identifier, session_id, question, json.dumps(trace), now, now),
            )
        return identifier

    def update_progress(self, session_id: str, identifier: str, agent: str, status: str, detail: str) -> None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT trace_json FROM research WHERE id = ? AND session_id = ?",
                (identifier, session_id),
            ).fetchone()
            if not row:
                return
            trace = json.loads(row["trace_json"])
            existing = next((item for item in trace if item["agent"] == agent and item["status"] == "running"), None)
            if existing:
                existing.update({"status": status, "detail": detail})
            else:
                trace.append({"agent": agent, "status": status, "detail": detail})
            connection.execute(
                "UPDATE research SET trace_json = ?, updated_at = ? WHERE id = ? AND session_id = ?",
                (json.dumps(trace, ensure_ascii=False), _now(), identifier, session_id),
            )

    def complete_research(self, session_id: str, identifier: str, result: dict[str, Any]) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE research SET status = 'complete', result_json = ?, updated_at = ? WHERE id = ? AND session_id = ?",
                (json.dumps(result, ensure_ascii=False), _now(), identifier, session_id),
            )

    def fail_research(self, session_id: str, identifier: str, message: str) -> None:
        self.update_progress(session_id, identifier, "ResearchOS", "failed", message)
        with self._connect() as connection:
            connection.execute(
                "UPDATE research SET status = 'failed', updated_at = ? WHERE id = ? AND session_id = ?",
                (_now(), identifier, session_id),
            )

    def get_research(self, session_id: str, identifier: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM research WHERE id = ? AND session_id = ?",
                (identifier, session_id),
            ).fetchone()
        if not row:
            return None
        result = dict(row)
        result["trace"] = json.loads(result.pop("trace_json"))
        raw = result.pop("result_json")
        result["result"] = json.loads(raw) if raw else None
        return result

    def list_research(self, session_id: str, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, question, status, created_at, updated_at, feedback FROM research WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def set_feedback(self, session_id: str, identifier: str, rating: int, note: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE research SET feedback = ?, feedback_note = ?, updated_at = ? WHERE id = ? AND session_id = ? AND status = 'complete'",
                (rating, note[:1000], _now(), identifier, session_id),
            )
        return cursor.rowcount == 1
