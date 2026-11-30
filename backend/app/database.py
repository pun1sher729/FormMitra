from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from typing import Any, Generator

from .config import settings


SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    mode TEXT NOT NULL DEFAULT 'EXPLORE',
    revision INTEGER NOT NULL DEFAULT 0,
    language TEXT NOT NULL DEFAULT 'en-IN',
    active_field TEXT,
    pending_field TEXT,
    triage_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS field_values (
    session_id TEXT NOT NULL,
    field_id TEXT NOT NULL,
    value_json TEXT NOT NULL,
    status TEXT NOT NULL,
    source_turn_id TEXT NOT NULL,
    updated_revision INTEGER NOT NULL,
    last_confirmed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (session_id, field_id),
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS operations (
    session_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (session_id, idempotency_key)
);
CREATE TABLE IF NOT EXISTS approvals (
    session_id TEXT PRIMARY KEY,
    revision INTEGER NOT NULL,
    validation_hash TEXT NOT NULL,
    approved_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS session_settings (
    session_id TEXT PRIMARY KEY,
    supervisor_prompt TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS documents (
    session_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    pdf_path TEXT NOT NULL,
    json_path TEXT NOT NULL,
    checksum TEXT NOT NULL,
    stale INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (session_id, revision),
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    revision INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS field_candidates (
    session_id TEXT NOT NULL,
    field_id TEXT NOT NULL,
    value_json TEXT NOT NULL,
    status TEXT NOT NULL,
    source_turn_id TEXT NOT NULL,
    created_revision INTEGER NOT NULL,
    ambiguity_json TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (session_id, field_id),
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);
"""

SESSION_COLUMNS = {
    "response_language": "TEXT NOT NULL DEFAULT 'en-IN'",
    "language_locked": "INTEGER NOT NULL DEFAULT 0",
    "response_style": "TEXT NOT NULL DEFAULT 'english'",
    "awaiting": "TEXT",
    "pending_clarification_json": "TEXT",
    "suspended_json": "TEXT NOT NULL DEFAULT '[]'",
    "paused_from_mode": "TEXT",
    "completed_at": "TEXT",
    "ended_reason": "TEXT",
}


def _ensure_columns(
    connection: sqlite3.Connection, table: str, columns: dict[str, str]
) -> None:
    """Adds any missing columns to a table. Safe to run repeatedly.

    Args:
        connection: Open SQLite connection.
        table: Table name (a trusted constant, not user input).
        columns: Column name to column definition, e.g. "TEXT" or
            "INTEGER NOT NULL DEFAULT 0".
    """
    existing = {
        row["name"]
        for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
    }
    for name, definition in columns.items():
        if name not in existing:
            connection.execute(
                f"ALTER TABLE {table} ADD COLUMN {name} {definition}"
            )


def initialize_database() -> None:
    settings.database_path.parent.mkdir(parents=True, exist_ok=True)
    with connect() as connection:
        connection.executescript(SCHEMA)
        _ensure_columns(connection, "sessions", SESSION_COLUMNS)


@contextmanager
def connect() -> Generator[sqlite3.Connection]:
    connection = sqlite3.connect(settings.database_path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


@contextmanager
def write_transaction() -> Generator[sqlite3.Connection]:
    """Opens a connection whose transaction takes the write lock up front.

    `connect()` uses implicit transactions, so a read-then-write check made
    through it holds no lock and two writers can interleave. Use this for
    check-then-write mutations: `BEGIN IMMEDIATE` makes the second writer
    wait (up to the busy timeout) and then see the first writer's result.

    Do not open another `connect()`/`write_transaction()` inside the block
    from the same thread: it would wait for this connection's lock until
    the busy timeout expires.

    Yields:
        A connection inside a write transaction. It commits on a normal exit
        and rolls back if the block raises.
    """
    connection = sqlite3.connect(
        settings.database_path, timeout=10, isolation_level=None
    )
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("BEGIN IMMEDIATE")
        try:
            yield connection
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
    finally:
        connection.close()


def decode_json(value: str | None, default: Any = None) -> Any:
    if value is None:
        return default
    return json.loads(value)


def encode_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def add_event(
    connection: sqlite3.Connection,
    session_id: str,
    event_type: str,
    revision: int,
    payload: dict[str, Any],
) -> int:
    cursor = connection.execute(
        "INSERT INTO events(session_id,event_type,revision,payload_json) VALUES(?,?,?,?)",
        (session_id, event_type, revision, encode_json(payload)),
    )
    return int(cursor.lastrowid)
