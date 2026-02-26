import sqlite3
import json
import logging
from contextlib import contextmanager
from datetime import datetime
from typing import Optional

import config

logger = logging.getLogger(__name__)


@contextmanager
def get_connection():
    conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                hashed_password TEXT NOT NULL,
                created_at TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS model_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                version_name TEXT UNIQUE NOT NULL,
                accuracy REAL NOT NULL,
                model_path TEXT NOT NULL,
                scaler_path TEXT NOT NULL,
                is_active INTEGER DEFAULT 0,
                created_at TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT DEFAULT (datetime('now')),
                amount REAL,
                features_json TEXT,
                prediction INTEGER,
                probability REAL,
                is_fraud INTEGER DEFAULT 0,
                node_id TEXT,
                encrypted_payload TEXT
            );

            CREATE TABLE IF NOT EXISTS drift_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detected_at TEXT DEFAULT (datetime('now')),
                reason TEXT,
                current_accuracy REAL,
                action_taken TEXT
            );
        """)
    logger.info("Database initialized at %s", config.DB_PATH)


def insert_user(username: str, hashed_password: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO users (username, hashed_password) VALUES (?, ?)",
            (username, hashed_password),
        )


def get_user(username: str) -> Optional[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()


def insert_transaction(
    amount: float,
    features: dict,
    prediction: int,
    probability: float,
    is_fraud: int,
    node_id: str,
    encrypted_payload: str = "",
) -> int:
    with get_connection() as conn:
        cursor = conn.execute(
            """INSERT INTO transactions
               (amount, features_json, prediction, probability, is_fraud, node_id, encrypted_payload)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                amount,
                json.dumps(features),
                prediction,
                probability,
                is_fraud,
                node_id,
                encrypted_payload,
            ),
        )
        return cursor.lastrowid


def get_recent_transactions(limit: int = 500) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM transactions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_all_transactions() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM transactions ORDER BY id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_transaction_count() -> int:
    with get_connection() as conn:
        return conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]


def get_fraud_count() -> int:
    with get_connection() as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE is_fraud = 1"
        ).fetchone()[0]


def insert_model_version(
    version_name: str, accuracy: float, model_path: str, scaler_path: str
) -> int:
    with get_connection() as conn:
        conn.execute("UPDATE model_versions SET is_active = 0")
        cursor = conn.execute(
            """INSERT INTO model_versions
               (version_name, accuracy, model_path, scaler_path, is_active)
               VALUES (?, ?, ?, ?, 1)""",
            (version_name, accuracy, str(model_path), str(scaler_path)),
        )
        return cursor.lastrowid


def get_active_model() -> Optional[dict]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM model_versions WHERE is_active = 1"
        ).fetchone()
    return dict(row) if row else None


def get_all_model_versions() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM model_versions ORDER BY id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def rollback_model(version_id: int) -> bool:
    with get_connection() as conn:
        conn.execute("UPDATE model_versions SET is_active = 0")
        affected = conn.execute(
            "UPDATE model_versions SET is_active = 1 WHERE id = ?", (version_id,)
        ).rowcount
    return affected > 0


def next_version_name() -> str:
    with get_connection() as conn:
        count = conn.execute("SELECT COUNT(*) FROM model_versions").fetchone()[0]
    return f"v{count + 1}"


def insert_drift_event(reason: str, accuracy: float, action: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO drift_events (reason, current_accuracy, action_taken) VALUES (?, ?, ?)",
            (reason, accuracy, action),
        )


def get_drift_events(limit: int = 20) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM drift_events ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]
