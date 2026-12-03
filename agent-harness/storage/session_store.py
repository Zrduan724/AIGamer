from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from core.events import now_ms
from core.session import Session


class SessionStore:
    """
    SQLite-backed persistence for:
    - Resumable Session checkpoints (Phase 5)
    - Cross-task Experience Memory & Domain Knowledge (Phase 5)
    - Versioned Persistent Controller Specifications (Phase 5)
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    domain TEXT NOT NULL,
                    task TEXT NOT NULL,
                    status TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_ms INTEGER NOT NULL,
                    updated_ms INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memory_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    domain TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    key TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_ms INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS controller_specs (
                    name TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    spec_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    created_ms INTEGER NOT NULL,
                    PRIMARY KEY (name, version)
                );
                """
            )

    # --- Sessions & Checkpoints ---

    def save(self, session: Session) -> None:
        payload = session.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, domain, task, status, step, payload_json, created_ms, updated_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    domain=excluded.domain,
                    task=excluded.task,
                    status=excluded.status,
                    step=excluded.step,
                    payload_json=excluded.payload_json,
                    updated_ms=excluded.updated_ms
                """,
                (
                    session.session_id,
                    session.domain,
                    session.task,
                    session.status,
                    session.step,
                    payload,
                    session.created_ms,
                    session.updated_ms,
                ),
            )

    def load(self, session_id: str) -> Session | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return Session.model_validate_json(row["payload_json"])

    def list_sessions(self, *, domain: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if domain:
                rows = conn.execute(
                    """
                    SELECT session_id, domain, task, status, step, created_ms, updated_ms
                    FROM sessions WHERE domain = ? ORDER BY updated_ms DESC LIMIT ?
                    """,
                    (domain, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT session_id, domain, task, status, step, created_ms, updated_ms
                    FROM sessions ORDER BY updated_ms DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    # --- Layered Memory (Experience + Domain Knowledge) ---

    def add_memory(
        self,
        *,
        domain: str,
        kind: str,
        key: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memory_entries (domain, kind, key, content, metadata_json, created_ms)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    domain,
                    kind,
                    key,
                    content,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    now_ms(),
                ),
            )

    def search_memory(
        self,
        query: str,
        *,
        domain: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, domain, kind, key, content, metadata_json, created_ms
                FROM memory_entries WHERE domain = ? ORDER BY created_ms DESC LIMIT 100
                """,
                (domain,),
            ).fetchall()

        tokens = [t.lower() for t in query.split() if len(t) >= 2]
        scored: list[tuple[int, dict[str, Any]]] = []
        for row in rows:
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json"))
            haystack = f"{item['key']} {item['content']}".lower()
            score = sum(1 for tok in tokens if tok in haystack)
            # Also match Chinese substrings directly if query contains CJK
            for ch_span in range(0, max(0, len(query) - 1), 2):
                sub = query[ch_span : ch_span + 2]
                if len(sub) == 2 and sub in haystack:
                    score += 2
            scored.append((score, item))

        scored.sort(key=lambda pair: (pair[0], pair[1]["created_ms"]), reverse=True)
        return [item for _, item in scored[:limit]]

    # --- Persistent Versioned Controller Library ---

    def save_controller_spec(
        self,
        *,
        name: str,
        spec_dict: dict[str, Any],
        status: str = "verified",
        metrics: dict[str, Any] | None = None,
    ) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_v FROM controller_specs WHERE name = ?",
                (name,),
            ).fetchone()
            next_version = int(row["max_v"]) + 1
            conn.execute(
                """
                INSERT INTO controller_specs (name, version, status, spec_json, metrics_json, created_ms)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    next_version,
                    status,
                    json.dumps(spec_dict, ensure_ascii=False),
                    json.dumps(metrics or {}, ensure_ascii=False),
                    now_ms(),
                ),
            )
        return next_version

    def load_controller_spec(
        self,
        name: str,
        *,
        version: int | None = None,
        verified_only: bool = True,
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            if version is not None:
                row = conn.execute(
                    "SELECT * FROM controller_specs WHERE name = ? AND version = ?",
                    (name, version),
                ).fetchone()
            elif verified_only:
                row = conn.execute(
                    """
                    SELECT * FROM controller_specs
                    WHERE name = ? AND status = 'verified'
                    ORDER BY version DESC LIMIT 1
                    """,
                    (name,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM controller_specs WHERE name = ? ORDER BY version DESC LIMIT 1",
                    (name,),
                ).fetchone()
        if row is None:
            return None
        return {
            "name": row["name"],
            "version": row["version"],
            "status": row["status"],
            "spec": json.loads(row["spec_json"]),
            "metrics": json.loads(row["metrics_json"]),
            "created_ms": row["created_ms"],
        }

    def list_controller_specs(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT name, version, status, metrics_json, created_ms
                FROM controller_specs ORDER BY name ASC, version DESC
                """
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["metrics"] = json.loads(item.pop("metrics_json"))
            out.append(item)
        return out


class SqliteMemoryProvider:
    """Adapts SessionStore to core.loop.MemoryProvider interface."""

    def __init__(self, store: SessionStore) -> None:
        self.store = store

    def retrieve_context(self, task: str, *, domain: str) -> str:
        entries = self.store.search_memory(task, domain=domain, limit=5)
        if not entries:
            return ""
        lines = [f"- ({e['kind']}) {e['key']}: {e['content']}" for e in entries]
        return "\n".join(lines)

    def record_experience(self, session: Session, *, summary: str) -> None:
        self.store.add_memory(
            domain=session.domain,
            kind="experience",
            key=session.task[:80],
            content=summary[:400],
            metadata={"session_id": session.session_id, "steps": session.step},
        )
