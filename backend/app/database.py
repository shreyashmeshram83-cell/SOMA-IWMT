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

            CREATE TABLE IF NOT EXISTS graph_nodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                node_type TEXT NOT NULL,
                node_key TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 1,
                last_seen TEXT NOT NULL DEFAULT (datetime('now')),
                UNIQUE(profile_id, node_type, node_key),
                FOREIGN KEY(profile_id) REFERENCES agent_profiles(id)
            );

            CREATE TABLE IF NOT EXISTS graph_edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                subject_id INTEGER NOT NULL,
                relation TEXT NOT NULL,
                object_id INTEGER NOT NULL,
                weight REAL NOT NULL DEFAULT 1,
                evidence_count INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                UNIQUE(profile_id, subject_id, relation, object_id),
                FOREIGN KEY(profile_id) REFERENCES agent_profiles(id),
                FOREIGN KEY(subject_id) REFERENCES graph_nodes(id),
                FOREIGN KEY(object_id) REFERENCES graph_nodes(id)
            );

            CREATE INDEX IF NOT EXISTS idx_graph_edges_profile_relation
                ON graph_edges(profile_id, relation, weight DESC);

            CREATE TABLE IF NOT EXISTS thought_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                trigger TEXT NOT NULL,
                text TEXT NOT NULL,
                f_value REAL,
                recall_similarity REAL,
                action TEXT,
                FOREIGN KEY(profile_id) REFERENCES agent_profiles(id)
            );

            CREATE INDEX IF NOT EXISTS idx_thought_log_profile_time
                ON thought_log(profile_id, id DESC);

            CREATE TABLE IF NOT EXISTS learning_corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL DEFAULT (datetime('now')),
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                correction TEXT NOT NULL,
                object_label TEXT,
                source_label TEXT,
                confidence REAL NOT NULL DEFAULT 1,
                FOREIGN KEY(profile_id) REFERENCES agent_profiles(id)
            );

            CREATE TABLE IF NOT EXISTS learned_object_labels (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                source_label TEXT NOT NULL,
                corrected_label TEXT NOT NULL,
                evidence_count INTEGER NOT NULL DEFAULT 1,
                confidence REAL NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                UNIQUE(profile_id, source_label),
                FOREIGN KEY(profile_id) REFERENCES agent_profiles(id)
            );

            CREATE TABLE IF NOT EXISTS action_outcomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                action TEXT NOT NULL,
                post_action_free_energy REAL NOT NULL,
                penalty REAL NOT NULL,
                context_hypervector BLOB,
                FOREIGN KEY(profile_id) REFERENCES agent_profiles(id)
            );

            CREATE TABLE IF NOT EXISTS dream_syntheses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                replay_count INTEGER NOT NULL,
                average_free_energy REAL NOT NULL,
                mean_policy_regret REAL NOT NULL,
                policy_weights_json TEXT NOT NULL,
                summary TEXT NOT NULL,
                FOREIGN KEY(profile_id) REFERENCES agent_profiles(id)
            );

            CREATE TABLE IF NOT EXISTS dream_processed_episodes (
                profile_id INTEGER NOT NULL,
                episode_id INTEGER NOT NULL,
                PRIMARY KEY(profile_id, episode_id),
                FOREIGN KEY(profile_id) REFERENCES agent_profiles(id),
                FOREIGN KEY(episode_id) REFERENCES episodes(id)
            );

            CREATE TABLE IF NOT EXISTS knowledge_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                query TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                url TEXT NOT NULL,
                hypervector BLOB NOT NULL,
                FOREIGN KEY(profile_id) REFERENCES agent_profiles(id)
            );

            CREATE TABLE IF NOT EXISTS visual_object_prototypes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                label TEXT NOT NULL,
                hypervector BLOB NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY(profile_id) REFERENCES agent_profiles(id)
            );

            CREATE INDEX IF NOT EXISTS idx_visual_prototypes_profile
                ON visual_object_prototypes(profile_id, id DESC);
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
        outcome_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(action_outcomes)")
        }
        if "context_hypervector" not in outcome_columns:
            connection.execute(
                "ALTER TABLE action_outcomes ADD COLUMN context_hypervector BLOB"
            )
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
