from __future__ import annotations

import json
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from app.database import connect
from app.graph_store import prune_graph_noise, record_world_context


DREAM_ABSENCE_SECONDS = 120.0
DREAM_BROADCAST_INTERVAL_SECONDS = 18.0
DREAM_REPLAY_LIMIT = 24
WAKE_AUDIO_RMS = 0.18
WAKE_TRACKPAD_VELOCITY = 0.08


@dataclass(frozen=True)
class DreamTransition:
    entered: bool = False
    woke: bool = False
    synthesis_due: bool = False


@dataclass(frozen=True)
class DreamSynthesis:
    profile_id: int
    timestamp: str
    replay_count: int
    average_free_energy: float
    mean_policy_regret: float
    policy_weights: dict[str, float]
    summary: str


class DreamState:
    def __init__(self) -> None:
        self._absent_since: float | None = None
        self._active = False
        self._next_broadcast = 0.0

    @property
    def active(self) -> bool:
        return self._active

    def update(
        self,
        sensor: dict[str, Any],
        now: float | None = None,
    ) -> DreamTransition:
        current = time.monotonic() if now is None else now
        vision = sensor.get("vision", {})
        person_present = int(vision.get("face_count", 0)) > 0
        hand_present = int(vision.get("hand_count", 0)) > 0
        trackpad_fresh = current - float(sensor.get("trackpad_updated_at", 0)) < 0.2
        wake_activity = (
            person_present
            or hand_present
            or float(sensor.get("audio_rms", 0)) >= WAKE_AUDIO_RMS
            or (
                trackpad_fresh
                and (
                    float(sensor.get("trackpad_velocity", 0)) >= WAKE_TRACKPAD_VELOCITY
                    or float(sensor.get("trackpad_pressure", 0)) >= 0.15
                )
            )
        )
        if wake_activity:
            self._absent_since = None
            if self._active:
                self._active = False
                return DreamTransition(woke=True)
            return DreamTransition()

        if self._absent_since is None:
            self._absent_since = current
        if not self._active and current - self._absent_since >= DREAM_ABSENCE_SECONDS:
            self._active = True
            self._next_broadcast = current + DREAM_BROADCAST_INTERVAL_SECONDS
            return DreamTransition(entered=True, synthesis_due=True)
        if self._active and current >= self._next_broadcast:
            self._next_broadcast = current + DREAM_BROADCAST_INTERVAL_SECONDS
            return DreamTransition(synthesis_due=True)
        return DreamTransition()


def consolidate_high_surprise_memories(profile_id: int) -> DreamSynthesis:
    with closing(connect()) as connection:
        rows = connection.execute(
            """
            SELECT e.id, e.timestamp, e.ignition, e.sensor_snapshot
            FROM episodes e
            LEFT JOIN dream_processed_episodes d
              ON d.profile_id=e.profile_id AND d.episode_id=e.id
            WHERE e.profile_id=? AND e.ignition>=2.5 AND d.episode_id IS NULL
            ORDER BY e.id DESC LIMIT ?
            """,
            (profile_id, DREAM_REPLAY_LIMIT),
        ).fetchall()
    snapshots: list[tuple[int, str, float, dict[str, Any]]] = []
    for episode_id, timestamp, free_energy, snapshot_json in rows:
        try:
            snapshot = json.loads(snapshot_json)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(snapshot, dict):
            snapshots.append((int(episode_id), str(timestamp), float(free_energy), snapshot))

    policy_weights: dict[str, float] = {}
    regrets: list[float] = []
    for _, _, _, snapshot in snapshots:
        scores = snapshot.get("policy_scores")
        action = snapshot.get("action")
        if not isinstance(scores, dict) or not scores:
            continue
        numeric_scores = {
            str(name): float(value)
            for name, value in scores.items()
            if isinstance(value, (int, float))
        }
        if not numeric_scores:
            continue
        best_action = min(numeric_scores, key=numeric_scores.get)
        policy_weights[best_action] = policy_weights.get(best_action, 0) + 1
        if action in numeric_scores:
            regrets.append(max(0.0, numeric_scores[str(action)] - numeric_scores[best_action]))
    total = sum(policy_weights.values())
    if total:
        policy_weights = {
            action: count / total
            for action, count in sorted(policy_weights.items())
        }
    average_f = (
        sum(item[2] for item in snapshots) / len(snapshots)
        if snapshots else 0.0
    )
    mean_regret = sum(regrets) / len(regrets) if regrets else 0.0
    timestamp = datetime.now(timezone.utc).isoformat()
    if snapshots:
        summary = (
            f"Replayed {len(snapshots)} new high-surprise episode(s); "
            f"mean F was {average_f:.2f}. Stored policy scores showed "
            f"{len(regrets)} comparable action choice(s), with mean alternative-policy "
            f"regret {mean_regret:.2f} G."
        )
    else:
        summary = "No new high-surprise episodes were available for consolidation."
    persisted_summary = f"[DREAM_SYNTHESIS] {summary}"

    with closing(connect()) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO dream_syntheses(
                    profile_id, timestamp, replay_count, average_free_energy,
                    mean_policy_regret, policy_weights_json, summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile_id,
                    timestamp,
                    len(snapshots),
                    average_f,
                    mean_regret,
                    json.dumps(policy_weights, sort_keys=True),
                    persisted_summary,
                ),
            )
            connection.executemany(
                """
                INSERT OR IGNORE INTO dream_processed_episodes(profile_id, episode_id)
                VALUES (?, ?)
                """,
                ((profile_id, item[0]) for item in snapshots),
            )
    for _, observed_at, free_energy, snapshot in snapshots:
        world_state = snapshot.get("world_state")
        if isinstance(world_state, dict):
            record_world_context(
                profile_id,
                world_state,
                str(snapshot.get("action", "hold_idle")),
                0.0,
                free_energy,
                observed_at=observed_at,
            )
    prune_graph_noise(profile_id)
    return DreamSynthesis(
        profile_id=profile_id,
        timestamp=timestamp,
        replay_count=len(snapshots),
        average_free_energy=average_f,
        mean_policy_regret=mean_regret,
        policy_weights=policy_weights,
        summary=persisted_summary,
    )


def list_dream_syntheses(profile_id: int, limit: int = 20) -> list[dict[str, Any]]:
    with closing(connect()) as connection:
        rows = connection.execute(
            """
            SELECT id, timestamp, replay_count, average_free_energy,
                   mean_policy_regret, policy_weights_json, summary
            FROM dream_syntheses
            WHERE profile_id=? ORDER BY id DESC LIMIT ?
            """,
            (profile_id, limit),
        ).fetchall()
    return [
        {
            "id": int(row[0]),
            "timestamp": row[1],
            "replay_count": int(row[2]),
            "average_free_energy": float(row[3]),
            "mean_policy_regret": float(row[4]),
            "policy_weights": json.loads(row[5]),
            "summary": row[6],
        }
        for row in reversed(rows)
    ]
