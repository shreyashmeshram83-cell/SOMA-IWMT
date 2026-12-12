from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import logging
import sqlite3
import threading
import time
from contextlib import closing
from typing import Any

import numpy as np

from app.database import connect


logger = logging.getLogger(__name__)
HYPERVECTOR_DIMENSIONS = 4096
PACKED_HYPERVECTOR_BYTES = HYPERVECTOR_DIMENSIONS // 8
AVERSIVE_SIMILARITY_THRESHOLD = 0.78
AVERSIVE_EPISODE_LIMIT = 10_000
MEMORY_QUEUE_SIZE = 32
HISTORY_INTERVAL_SECONDS = 1.0
HISTORY_LIMIT_PER_PROFILE = 10_000
IGNITION_FREE_ENERGY_THRESHOLD = 2.5
IGNITION_COOLDOWN_SECONDS = 3.0
ADAPTATION_RATE = 0.01
SIMILARITY_INDEX_BANDS = 8
DIRICHLET_PRIOR_STRENGTH = 20.0
DIRICHLET_MIN_CONCENTRATION = 0.1
DIRICHLET_MAX_CONCENTRATION = 100.0
_POPCOUNT = np.array([int(value).bit_count() for value in range(256)], dtype=np.uint8)
_ACTION_INDEX = {
    "hold_idle": 0,
    "orient_gaze_to_motion": 1,
    "emit_curious_chirp": 2,
    "enter_soothe_posture": 3,
    "throttle_low_power": 4,
}


@dataclass(frozen=True)
class MemoryTick:
    profile_id: int
    timestamp: str
    surprisal: float
    variational_free_energy: float
    expected_free_energy: float
    observations: Mapping[str, int]
    beliefs: Mapping[str, tuple[float, ...]]
    focus_target: str
    action: str
    ignition: bool
    policy_scores: Mapping[str, float] | None = None
    world_state: Mapping[str, Any] | None = None
    semantic_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class MemoryRecall:
    profile_id: int
    similarity: float
    bias_strength: float
    episode_id: int | None
    lookup_ms: float
    updated_at: float


def _stable_seed(value: str) -> int:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


@lru_cache(maxsize=512)
def _bipolar_key(name: str) -> np.ndarray:
    return np.random.default_rng(_stable_seed(f"key:{name}")).choice(
        np.array([-1, 1], dtype=np.int8),
        size=HYPERVECTOR_DIMENSIONS,
    )


@lru_cache(maxsize=2048)
def _bipolar_value(value: str) -> np.ndarray:
    return np.random.default_rng(_stable_seed(f"value:{value}")).choice(
        np.array([-1, 1], dtype=np.int8),
        size=HYPERVECTOR_DIMENSIONS,
    )


def encode_hypervector(tick: MemoryTick) -> bytes:
    features: list[tuple[str, str]] = []
    features.extend(
        (f"observation:{name}", str(value))
        for name, value in sorted(tick.observations.items())
    )
    for factor, belief in sorted(tick.beliefs.items()):
        features.append((f"belief:{factor}", str(int(np.argmax(belief)))))
    features.extend(
        (
            ("focus", tick.focus_target),
            ("action", tick.action),
            ("free_energy", str(max(0, min(31, int(tick.variational_free_energy * 2))))),
            ("expected_free_energy", str(max(0, min(31, int(tick.expected_free_energy * 2))))),
            ("surprisal", str(max(0, min(31, int(tick.surprisal * 2))))),
        )
    )
    if tick.world_state:
        features.extend(
            (f"world:{key}", str(value))
            for key, value in sorted(tick.world_state.items())
            if isinstance(value, (str, int, float, bool))
        )
    features.extend(
        ("knowledge_term", term.casefold())
        for term in tick.semantic_terms
    )

    bundled = np.zeros(HYPERVECTOR_DIMENSIONS, dtype=np.int16)
    for name, value in features:
        bundled += _bipolar_key(name) * _bipolar_value(value)
    return np.packbits(bundled >= 0, bitorder="little").tobytes()


def cosine_similarity_packed(query: bytes, candidates: np.ndarray) -> np.ndarray:
    if len(query) != PACKED_HYPERVECTOR_BYTES:
        raise ValueError(f"Expected a {PACKED_HYPERVECTOR_BYTES}-byte packed hypervector")
    if candidates.ndim != 2 or candidates.shape[1] != PACKED_HYPERVECTOR_BYTES:
        raise ValueError("Candidate hypervectors must have shape (n, 512)")
    if candidates.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    distances = _POPCOUNT[np.bitwise_xor(candidates, np.frombuffer(query, dtype=np.uint8))]
    hamming = distances.sum(axis=1, dtype=np.uint16)
    return (1.0 - 2.0 * hamming.astype(np.float32) / HYPERVECTOR_DIMENSIONS)


def build_similarity_index(vectors: list[tuple[int, bytes]]) -> list[dict[int, list[int]]]:
    index: list[dict[int, list[int]]] = [
        {} for _ in range(SIMILARITY_INDEX_BANDS)
    ]
    for position, (_, vector) in enumerate(vectors):
        for band, value in enumerate(vector[:SIMILARITY_INDEX_BANDS]):
            index[band].setdefault(value, []).append(position)
    return index


def indexed_cosine_match(
    query: bytes,
    vectors: list[tuple[int, bytes]],
    index: list[dict[int, list[int]]],
) -> tuple[float, int | None]:
    positions: set[int] = set()
    for band, value in enumerate(query[:SIMILARITY_INDEX_BANDS]):
        positions.update(index[band].get(value, ()))
    if not positions:
        return 0.0, None
    ordered_positions = sorted(positions, reverse=True)
    candidates = np.frombuffer(
        b"".join(vectors[position][1] for position in ordered_positions),
        dtype=np.uint8,
    ).reshape(-1, PACKED_HYPERVECTOR_BYTES)
    similarities = cosine_similarity_packed(query, candidates)
    best_index = int(np.argmax(similarities))
    best_position = ordered_positions[best_index]
    return float(similarities[best_index]), vectors[best_position][0]


def load_aversive_vectors(profile_id: int) -> list[tuple[int, bytes]]:
    with closing(connect()) as connection:
        rows = connection.execute(
            """
            SELECT id, hypervector
            FROM episodes
            WHERE profile_id = ? AND valence < 0 AND hypervector IS NOT NULL
            ORDER BY id DESC
            LIMIT ?
            """,
            (profile_id, AVERSIVE_EPISODE_LIMIT),
        ).fetchall()
    return [(int(episode_id), bytes(vector)) for episode_id, vector in reversed(rows)]


def store_tick(
    tick: MemoryTick,
    hypervector: bytes,
    recall_similarity: float,
    lookup_ms: float,
    write_history: bool,
) -> int | None:
    valence = (
        -1.0
        if tick.ignition and tick.variational_free_energy > IGNITION_FREE_ENERGY_THRESHOLD
        else 0.0
    )
    with closing(connect()) as connection:
        with connection:
            if tick.ignition:
                cursor = connection.execute(
                    """
                    INSERT INTO episodes(
                        profile_id, timestamp, ignition, sensor_snapshot, hypervector, valence
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tick.profile_id,
                        tick.timestamp,
                        tick.variational_free_energy,
                        json.dumps({
                            "observations": tick.observations,
                            "beliefs": tick.beliefs,
                            "focus_target": tick.focus_target,
                            "action": tick.action,
                            "surprisal": tick.surprisal,
                            "expected_free_energy": tick.expected_free_energy,
                            "policy_scores": tick.policy_scores or {},
                            "world_state": tick.world_state or {},
                        }),
                        sqlite3.Binary(hypervector),
                        valence,
                    ),
                )
                episode_id = int(cursor.lastrowid)
            else:
                episode_id = None

            if write_history:
                connection.execute(
                    """
                    INSERT INTO cognition_history(
                        profile_id, timestamp, surprisal, variational_free_energy,
                        expected_free_energy, ignition, focus_target, action,
                        recall_similarity, lookup_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tick.profile_id,
                        tick.timestamp,
                        tick.surprisal,
                        tick.variational_free_energy,
                        tick.expected_free_energy,
                        int(tick.ignition),
                        tick.focus_target,
                        tick.action,
                        recall_similarity,
                        lookup_ms,
                    ),
                )
                connection.execute(
                    """
                    DELETE FROM cognition_history
                    WHERE profile_id = ? AND id NOT IN (
                        SELECT id FROM cognition_history
                        WHERE profile_id = ? ORDER BY id DESC LIMIT ?
                    )
                    """,
                    (tick.profile_id, tick.profile_id, HISTORY_LIMIT_PER_PROFILE),
                )
    return episode_id


def count_aversive_episodes(profile_id: int) -> int:
    with closing(connect()) as connection:
        row = connection.execute(
            "SELECT COUNT(*) FROM episodes WHERE profile_id = ? AND valence < 0",
            (profile_id,),
        ).fetchone()
    return int(row[0])


def read_history(profile_id: int, limit: int = 180) -> list[dict[str, Any]]:
    with closing(connect()) as connection:
        rows = connection.execute(
            """
            SELECT timestamp, surprisal, variational_free_energy,
                   expected_free_energy, ignition, focus_target, action,
                   recall_similarity, lookup_ms
            FROM cognition_history
            WHERE profile_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (profile_id, limit),
        ).fetchall()
    return [
        {
            "timestamp": row[0],
            "surprisal": float(row[1]),
            "variational_free_energy": float(row[2]),
            "expected_free_energy": float(row[3]),
            "ignition": bool(row[4]),
            "focus_target": row[5],
            "action": row[6],
            "recall_similarity": float(row[7]),
            "lookup_ms": float(row[8]),
        }
        for row in reversed(rows)
    ]


class EpisodicMemoryWorker:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[MemoryTick] = asyncio.Queue(maxsize=MEMORY_QUEUE_SIZE)
        self._task: asyncio.Task[None] | None = None
        self._vectors: dict[int, list[tuple[int, bytes]]] = {}
        self._indices: dict[int, list[dict[int, list[int]]]] = {}
        self._recalls: dict[int, MemoryRecall] = {}
        self._last_history_write: dict[int, float] = {}
        self._baseline: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
        self._concentrations: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
        self._adapted: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
        self._previous_ticks: dict[int, MemoryTick] = {}
        self._state_lock = threading.Lock()
        self.dropped_samples = 0
        self.last_error: str | None = None

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self.queue = asyncio.Queue(maxsize=MEMORY_QUEUE_SIZE)
        self._vectors.clear()
        self._indices.clear()
        self._recalls.clear()
        self._last_history_write.clear()
        self._previous_ticks.clear()
        self.dropped_samples = 0
        self.last_error = None
        self._task = asyncio.create_task(self._run(), name="episodic-memory-worker")

    def configure_profile(
        self,
        profile_id: int,
        likelihoods: list[np.ndarray],
        transitions: list[np.ndarray],
    ) -> None:
        baseline_a = [np.asarray(matrix, dtype=np.float64).copy() for matrix in likelihoods]
        baseline_b = [np.asarray(matrix, dtype=np.float64).copy() for matrix in transitions]
        prior_a = [matrix * DIRICHLET_PRIOR_STRENGTH for matrix in baseline_a]
        prior_b = [matrix * DIRICHLET_PRIOR_STRENGTH for matrix in baseline_b]
        with closing(connect()) as connection:
            row = connection.execute(
                "SELECT concentration_json FROM cognition_adaptation WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
        if row is None:
            concentration_a, concentration_b = prior_a, prior_b
        else:
            stored = json.loads(row[0])
            concentration_a = [
                np.asarray(values, dtype=np.float64).reshape(base.shape)
                for values, base in zip(stored["A"], baseline_a, strict=True)
            ]
            concentration_b = [
                np.asarray(values, dtype=np.float64).reshape(base.shape)
                for values, base in zip(stored["B"], baseline_b, strict=True)
            ]
        with self._state_lock:
            self._baseline[profile_id] = (baseline_a, baseline_b)
            self._concentrations[profile_id] = (concentration_a, concentration_b)
            self._adapted[profile_id] = (
                _normalize_concentrations(concentration_a, axis=0),
                _normalize_concentrations(concentration_b, axis=0),
            )

    def adapted_matrices(
        self,
        profile_id: int,
    ) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
        with self._state_lock:
            matrices = self._adapted.get(profile_id)
        if matrices is None:
            return None
        return (
            [matrix.copy() for matrix in matrices[0]],
            [matrix.copy() for matrix in matrices[1]],
        )

    async def stop(self) -> None:
        if self._task is None:
            return
        try:
            await asyncio.wait_for(self.queue.join(), timeout=5)
        except TimeoutError:
            logger.warning("Timed out draining episodic memory queue during shutdown")
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None

    def submit(self, tick: MemoryTick) -> None:
        if self._task is None or self._task.done():
            raise RuntimeError("Episodic memory worker is not running")
        try:
            self.queue.put_nowait(tick)
        except asyncio.QueueFull:
            self.dropped_samples += 1
            logger.warning(
                "Episodic memory queue full; dropping sample %s for profile %s",
                tick.timestamp,
                tick.profile_id,
            )

    def recall_for(self, profile_id: int) -> MemoryRecall:
        with self._state_lock:
            recall = self._recalls.get(profile_id)
        if recall is None or time.monotonic() - recall.updated_at > 1.0:
            return MemoryRecall(profile_id, 0.0, 0.0, None, 0.0, time.monotonic())
        return recall

    async def _run(self) -> None:
        while True:
            tick = await self.queue.get()
            try:
                recall, episode_id = await asyncio.to_thread(self._process_tick, tick)
                with self._state_lock:
                    self._recalls[tick.profile_id] = recall
                if episode_id is not None and recall.similarity >= AVERSIVE_SIMILARITY_THRESHOLD:
                    logger.info(
                        "Aversive episode %s was similar to a prior trace (%.3f)",
                        episode_id,
                        recall.similarity,
                    )
            except (OSError, sqlite3.Error, ValueError, TypeError) as error:
                self.last_error = str(error)
                logger.exception("Episodic memory processing failed")
            finally:
                self.queue.task_done()

    def _process_tick(self, tick: MemoryTick) -> tuple[MemoryRecall, int | None]:
        with self._state_lock:
            has_baseline = tick.profile_id in self._baseline
        if has_baseline:
            self._adapt_dirichlet_parameters(tick)
        vectors = self._vectors.get(tick.profile_id)
        if vectors is None:
            vectors = load_aversive_vectors(tick.profile_id)
            self._vectors[tick.profile_id] = vectors
            self._indices[tick.profile_id] = build_similarity_index(vectors)

        encoded = encode_hypervector(tick)
        lookup_started = time.perf_counter()
        similarity, episode_id = indexed_cosine_match(
            encoded,
            vectors,
            self._indices[tick.profile_id],
        )
        lookup_ms = (time.perf_counter() - lookup_started) * 1000
        matched = similarity >= AVERSIVE_SIMILARITY_THRESHOLD
        bias_strength = (
            min(1.0, max(0.0, (similarity - AVERSIVE_SIMILARITY_THRESHOLD) / (1.0 - AVERSIVE_SIMILARITY_THRESHOLD)))
            if matched
            else 0.0
        )
        recall = MemoryRecall(
            profile_id=tick.profile_id,
            similarity=similarity,
            bias_strength=bias_strength,
            episode_id=episode_id if matched else None,
            lookup_ms=lookup_ms,
            updated_at=time.monotonic(),
        )
        now = time.monotonic()
        write_history = (
            tick.ignition
            or now - self._last_history_write.get(tick.profile_id, 0)
            >= HISTORY_INTERVAL_SECONDS
        )
        stored_episode_id = store_tick(
            tick,
            encoded,
            similarity,
            lookup_ms,
            write_history,
        )
        if write_history:
            self._last_history_write[tick.profile_id] = now
        if stored_episode_id is not None and tick.variational_free_energy > IGNITION_FREE_ENERGY_THRESHOLD:
            position = len(vectors)
            vectors.append((stored_episode_id, encoded))
            for band, value in enumerate(encoded[:SIMILARITY_INDEX_BANDS]):
                self._indices[tick.profile_id][band].setdefault(value, []).append(position)
            if len(vectors) > AVERSIVE_EPISODE_LIMIT:
                del vectors[:-AVERSIVE_EPISODE_LIMIT]
                self._indices[tick.profile_id] = build_similarity_index(vectors)
        return recall, stored_episode_id

    def _adapt_dirichlet_parameters(self, tick: MemoryTick) -> None:
        with self._state_lock:
            baseline_a, baseline_b = self._baseline[tick.profile_id]
            concentrations_a, concentrations_b = self._concentrations[tick.profile_id]
        prior_a = [matrix * DIRICHLET_PRIOR_STRENGTH for matrix in baseline_a]
        prior_b = [matrix * DIRICHLET_PRIOR_STRENGTH for matrix in baseline_b]
        adapted_a = [
            np.clip(
                prior + (counts - prior) * (1.0 - ADAPTATION_RATE),
                DIRICHLET_MIN_CONCENTRATION,
                DIRICHLET_MAX_CONCENTRATION,
            )
            for counts, prior in zip(concentrations_a, prior_a, strict=True)
        ]
        adapted_b = [
            np.clip(
                prior + (counts - prior) * (1.0 - ADAPTATION_RATE),
                DIRICHLET_MIN_CONCENTRATION,
                DIRICHLET_MAX_CONCENTRATION,
            )
            for counts, prior in zip(concentrations_b, prior_b, strict=True)
        ]
        evidence_scale = DIRICHLET_PRIOR_STRENGTH * ADAPTATION_RATE
        belief_vectors = {
            "env_activity": np.asarray(tick.beliefs["env_activity"], dtype=np.float64),
            "user_engagement": np.asarray(tick.beliefs["user_engagement"], dtype=np.float64),
            "internal_homeostasis": np.asarray(
                tick.beliefs["internal_homeostasis"],
                dtype=np.float64,
            ),
        }
        obs = list(tick.observations.values())
        dependencies = ((0, 1), (0,), (1,), (2,))
        factor_names = ("env_activity", "user_engagement", "internal_homeostasis")
        for modality, (observation, factors) in enumerate(zip(obs, dependencies, strict=True)):
            weights = belief_vectors[factor_names[factors[0]]]
            for factor in factors[1:]:
                weights = np.multiply.outer(
                    weights,
                    belief_vectors[factor_names[factor]],
                )
            index = (observation, *([slice(None)] * len(factors)))
            adapted_a[modality][index] += evidence_scale * weights

        previous = self._previous_ticks.get(tick.profile_id)
        mistake_penalty = 0.0
        if previous is not None:
            previous_beliefs = {
                "env_activity": np.asarray(previous.beliefs["env_activity"], dtype=np.float64),
                "user_engagement": np.asarray(previous.beliefs["user_engagement"], dtype=np.float64),
                "internal_homeostasis": np.asarray(
                    previous.beliefs["internal_homeostasis"],
                    dtype=np.float64,
                ),
            }
            action_index = _ACTION_INDEX[previous.action]
            if tick.variational_free_energy > 2.2:
                mistake_penalty = min(
                    0.25,
                    (tick.variational_free_energy - 2.2) * 0.08,
                )
            for factor, factor_name in enumerate(factor_names):
                transition_evidence = np.outer(
                    belief_vectors[factor_name],
                    previous_beliefs[factor_name],
                )
                adapted_b[factor][:, :, action_index] += evidence_scale * transition_evidence
                if mistake_penalty:
                    adapted_b[factor][:, :, action_index] -= (
                        mistake_penalty * transition_evidence
                    )
                    adapted_b[factor] = np.clip(
                        adapted_b[factor],
                        DIRICHLET_MIN_CONCENTRATION,
                        DIRICHLET_MAX_CONCENTRATION,
                    )

        with closing(connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO cognition_adaptation(profile_id, concentration_json, updated_at)
                    VALUES (?, ?, datetime('now'))
                    ON CONFLICT(profile_id) DO UPDATE SET
                        concentration_json = excluded.concentration_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        tick.profile_id,
                        json.dumps({
                            "A": [matrix.tolist() for matrix in adapted_a],
                            "B": [matrix.tolist() for matrix in adapted_b],
                        }),
                    ),
                )
                if previous is not None and tick.variational_free_energy > 2.2:
                    connection.execute(
                        """
                        INSERT INTO action_outcomes(
                            profile_id, timestamp, action, post_action_free_energy,
                            penalty, context_hypervector
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            tick.profile_id,
                            tick.timestamp,
                            previous.action,
                            tick.variational_free_energy,
                            mistake_penalty,
                            encode_hypervector(previous),
                        ),
                    )
        self._previous_ticks[tick.profile_id] = tick
        with self._state_lock:
            self._concentrations[tick.profile_id] = (adapted_a, adapted_b)
            self._adapted[tick.profile_id] = (
                _normalize_concentrations(adapted_a, axis=0),
                _normalize_concentrations(adapted_b, axis=0),
            )


def _normalize_concentrations(
    concentrations: list[np.ndarray],
    axis: int,
) -> list[np.ndarray]:
    return [
        np.expand_dims(matrix / np.maximum(matrix.sum(axis=axis, keepdims=True), 1e-12), axis=0)
        for matrix in concentrations
    ]
