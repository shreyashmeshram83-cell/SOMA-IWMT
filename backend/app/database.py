from __future__ import annotations

import sqlite3
from pathlib import Path


DB_PATH = Path(__file__).resolve().parents[2] / "data" / "soma.db"


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, check_same_thread=False)
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA busy_timeout=3000")
    return connection


def initialize() -> None:
    with connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS agent_profiles (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS personality_priors (
                profile_id INTEGER PRIMARY KEY,
                curiosity REAL NOT NULL DEFAULT 0.5,
                stress_threshold REAL NOT NULL DEFAULT 0.7,
                updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY(profile_id) REFERENCES agent_profiles(id)
            );

            CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_profiles_name
                ON agent_profiles(name COLLATE NOCASE);

            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL DEFAULT (datetime('now')),
                ignition REAL NOT NULL,
                sensor_snapshot TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS cognition_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                surprisal REAL NOT NULL,
                variational_free_energy REAL NOT NULL,
                expected_free_energy REAL NOT NULL,
                ignition INTEGER NOT NULL,
                focus_target TEXT NOT NULL,
                action TEXT NOT NULL,
                recall_similarity REAL NOT NULL DEFAULT 0,
                lookup_ms REAL NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS cognition_adaptation (
                profile_id INTEGER PRIMARY KEY,
                concentration_json TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY(profile_id) REFERENCES agent_profiles(id)
            );
            """
        )
        episode_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(episodes)")
        }
        for column, definition in (
            ("profile_id", "INTEGER NOT NULL DEFAULT 1"),
            ("hypervector", "BLOB"),
            ("valence", "REAL NOT NULL DEFAULT 0"),
        ):
            if column not in episode_columns:
                connection.execute(f"ALTER TABLE episodes ADD COLUMN {column} {definition}")
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_episodes_profile_valence "
            "ON episodes(profile_id, valence, id DESC)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_cognition_history_profile_time "
            "ON cognition_history(profile_id, id DESC)"
        )
        connection.execute(
            "INSERT OR IGNORE INTO agent_profiles(id, name) VALUES (1, 'Default')"
        )
        connection.execute(
            "INSERT OR IGNORE INTO personality_priors(profile_id) VALUES (1)"
        )
