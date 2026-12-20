"""SQLite audit logger for traceable triage decisions and human overrides."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

from src.schemas import TriageResponse


class AuditLogger:
    """Persists triage decisions and human review notes to SQLite."""

    def __init__(self, db_path: str | Path = "data/audit.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS triage_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT UNIQUE NOT NULL,
                    rubric_id TEXT NOT NULL,
                    candidate_name TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    weighted_score REAL NOT NULL,
                    hard_blocker_triggered INTEGER NOT NULL,
                    human_reviewer TEXT,
                    human_notes TEXT,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log(self, response: TriageResponse) -> None:
        """Insert or update an audit entry for a completed triage thread."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO triage_audit (
                    thread_id, rubric_id, candidate_name, outcome,
                    weighted_score, hard_blocker_triggered,
                    human_reviewer, human_notes, payload_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    outcome=excluded.outcome,
                    weighted_score=excluded.weighted_score,
                    human_reviewer=excluded.human_reviewer,
                    human_notes=excluded.human_notes,
                    payload_json=excluded.payload_json
                """,
                (
                    response.thread_id,
                    response.rubric_id,
                    response.candidate_name,
                    response.outcome.value,
                    response.weighted_score,
                    int(response.hard_blocker_triggered),
                    response.human_reviewer,
                    response.human_notes,
                    json.dumps(response.model_dump()),
                    response.timestamp,
                ),
            )
            conn.commit()

    def list_entries(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return recent audit log records."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT thread_id, rubric_id, candidate_name, outcome,
                       weighted_score, hard_blocker_triggered,
                       human_reviewer, human_notes, created_at
                FROM triage_audit
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
