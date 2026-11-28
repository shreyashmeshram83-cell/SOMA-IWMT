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
            """
        )
        connection.execute(
            "INSERT OR IGNORE INTO agent_profiles(id, name) VALUES (1, 'Default')"
        )
        connection.execute(
            "INSERT OR IGNORE INTO personality_priors(profile_id) VALUES (1)"
        )
