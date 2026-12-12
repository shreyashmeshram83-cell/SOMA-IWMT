from __future__ import annotations

import json
from contextlib import closing
from dataclasses import dataclass
from typing import Any

from app.api.schemas import CognitionPayload
from app.database import connect


@dataclass(frozen=True)
class SpreadingEpisode:
    episode_id: int
    timestamp: str
    free_energy: float
    action: str
    observations: dict[str, int]
    focus_target: str


@dataclass(frozen=True)
class NarsInference:
    statement: str
    antecedent: str
    consequent: str
    frequency: float
    confidence: float
    evidence_count: int
    supporting_episode: SpreadingEpisode | None = None


def spreading_activation_episodes(
    profile_id: int,
    cause_cue: str | None = None,
    limit: int = 25,
) -> list[SpreadingEpisode]:
    with closing(connect()) as connection:
        rows = connection.execute(
            """
            SELECT id, timestamp, ignition, sensor_snapshot
            FROM episodes
            WHERE profile_id=?
            ORDER BY id DESC
            LIMIT ?
            """,
            (profile_id, limit),
        ).fetchall()

    scored: list[tuple[float, SpreadingEpisode]] = []
    for episode_id, timestamp, free_energy, snapshot_json in rows:
        try:
            snapshot = json.loads(snapshot_json)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(snapshot, dict):
            continue
        obs = snapshot.get("observations") or {}
        if not isinstance(obs, dict):
            obs = {}
        episode = SpreadingEpisode(
            episode_id=int(episode_id),
            timestamp=str(timestamp),
            free_energy=float(free_energy),
            action=str(snapshot.get("action", "hold_idle")),
            observations={str(k): int(v) for k, v in obs.items() if isinstance(v, (int, float))},
            focus_target=str(snapshot.get("focus_target", "")),
        )
        activation = min(1.5, episode.free_energy / 2.5)
        if cause_cue == "loud_audio" and episode.observations.get("audio_obs", 0) >= 2:
            activation += 1.2
        elif cause_cue == "rapid_motion" and episode.observations.get("vision_obs", 0) in (1, 3):
            activation += 1.0
        elif cause_cue == "high_load" and episode.observations.get("interoception_obs", 0) == 1:
            activation += 1.0
        elif cause_cue == "touch" and episode.observations.get("tactile_obs", 0) >= 1:
            activation += 1.0
        scored.append((activation, episode))

    scored.sort(key=lambda item: (item[0], item[1].free_energy), reverse=True)
    return [item[1] for item in scored[:5]]


def deduce_causal_implication(
    profile_id: int,
    cause_cue: str | None,
    target_action: str | None,
    payload: CognitionPayload | None,
    graph_edges: list[dict[str, Any]] | None = None,
) -> NarsInference:
    episodes = spreading_activation_episodes(profile_id, cause_cue=cause_cue)
    matching_episode = episodes[0] if episodes else None

    antecedent = cause_cue or (
        "loud_audio"
        if payload and payload.observations.get("audio_obs", 0) >= 3
        else "rapid_motion"
        if payload and payload.observations.get("vision_obs", 0) == 3
        else "high_load"
        if payload and payload.observations.get("interoception_obs", 0) == 1
        else "novel_stimulus"
    )
    consequent = target_action or (
        "startle_recoil"
        if payload and payload.variational_free_energy > 2.5
        else payload.action
        if payload
        else "orient_gaze_to_motion"
    )

    positive_evidence = 1.0
    total_evidence = 1.0
    for ep in episodes:
        total_evidence += 1.0
        if cause_cue == "loud_audio" and ep.observations.get("audio_obs", 0) >= 2:
            positive_evidence += 1.0
        elif cause_cue == "rapid_motion" and ep.observations.get("vision_obs", 0) in (1, 3):
            positive_evidence += 1.0
        elif cause_cue == "high_load" and ep.observations.get("interoception_obs", 0) == 1:
            positive_evidence += 1.0
        elif ep.free_energy > 2.5:
            positive_evidence += 0.8

    for edge in graph_edges or ():
        total_evidence += 0.5
        positive_evidence += min(0.5, float(edge.get("weight", 0.5)) * 0.5)

    if matching_episode and matching_episode.free_energy >= 2.5:
        positive_evidence += 2.0
        total_evidence += 2.0

    frequency = min(0.99, max(0.5, positive_evidence / max(total_evidence, 1.0)))
    # NARS confidence c = w / (w + k) with horizon k = 1.0
    confidence = min(0.95, max(0.5, total_evidence / (total_evidence + 1.0)))
    statement = f"<{antecedent} =/> {consequent}>"
    return NarsInference(
        statement=statement,
        antecedent=antecedent,
        consequent=consequent,
        frequency=round(frequency, 2),
        confidence=round(confidence, 2),
        evidence_count=int(round(total_evidence)),
        supporting_episode=matching_episode,
    )
