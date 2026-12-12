import time

import numpy as np

from app import database
from app.cognition import ActiveInferenceModel
from app.memory import (
    DIRICHLET_MAX_CONCENTRATION,
    DIRICHLET_MIN_CONCENTRATION,
    HYPERVECTOR_DIMENSIONS,
    PACKED_HYPERVECTOR_BYTES,
    EpisodicMemoryWorker,
    MemoryTick,
    build_similarity_index,
    cosine_similarity_packed,
    encode_hypervector,
    indexed_cosine_match,
    read_history,
)
from app.sensors.state import SensorState


def _tick(*, ignition: bool = False, energy: float = 3.0) -> MemoryTick:
    return MemoryTick(
        profile_id=1,
        timestamp="2025-01-01T00:00:00+00:00",
        surprisal=2.2,
        variational_free_energy=energy,
        expected_free_energy=1.1,
        observations={
            "vision_obs": 1,
            "audio_obs": 2,
            "tactile_obs": 0,
            "interoception_obs": 0,
        },
        beliefs={
            "env_activity": (0.2, 0.7, 0.1),
            "user_engagement": (0.1, 0.8, 0.1),
            "internal_homeostasis": (0.8, 0.1, 0.1),
        },
        focus_target="vision_obs",
        action="orient_gaze_to_motion",
        ignition=ignition,
    )


def test_hypervector_encoding_is_deterministic_and_packed() -> None:
    tick = _tick()

    encoded = encode_hypervector(tick)

    assert len(encoded) == PACKED_HYPERVECTOR_BYTES
    assert HYPERVECTOR_DIMENSIONS == 4096
    assert encoded == encode_hypervector(tick)


def test_packed_cosine_similarity_returns_exact_match_and_empty_result() -> None:
    encoded = encode_hypervector(_tick())
    candidates = np.frombuffer(encoded * 2, dtype=np.uint8).reshape(2, -1)

    similarities = cosine_similarity_packed(encoded, candidates)

    assert similarities.tolist() == [1.0, 1.0]
    assert cosine_similarity_packed(encoded, np.empty((0, 512), dtype=np.uint8)).size == 0


def test_similarity_index_finds_a_trace_above_the_recall_threshold() -> None:
    query = encode_hypervector(_tick())
    query_bits = np.unpackbits(np.frombuffer(query, dtype=np.uint8), bitorder="little")
    perturbed = query_bits.copy()
    perturbed[np.random.default_rng(7).choice(len(perturbed), 410, replace=False)] ^= 1
    candidate = np.packbits(perturbed, bitorder="little").tobytes()
    vectors = [(17, candidate)]

    similarity, episode_id = indexed_cosine_match(
        query,
        vectors,
        build_similarity_index(vectors),
    )

    assert similarity == np.float32(1 - 2 * 410 / 4096)
    assert episode_id == 17


def test_background_processor_persists_and_recalls_aversive_episodes(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()
    worker = EpisodicMemoryWorker()

    first_recall, episode_id = worker._process_tick(_tick(ignition=True))
    second_recall, second_episode_id = worker._process_tick(_tick())

    assert first_recall.similarity == 0
    assert episode_id is not None
    assert second_episode_id is None
    assert second_recall.similarity == 1
    assert second_recall.bias_strength == 1
    assert second_recall.episode_id == episode_id
    history = read_history(1)
    assert len(history) == 1
    assert history[0]["ignition"] is True


def test_background_dirichlet_adaptation_updates_and_persists_model_matrices(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()
    model = ActiveInferenceModel()
    worker = EpisodicMemoryWorker()
    worker.configure_profile(1, model._A, model._B)
    original_a, original_b = worker.adapted_matrices(1)

    worker._process_tick(_tick())
    worker._process_tick(_tick())
    adapted_a, adapted_b = worker.adapted_matrices(1)

    assert any(
        not np.allclose(before, after)
        for before, after in zip(original_a, adapted_a, strict=True)
    )
    assert any(
        not np.allclose(before, after)
        for before, after in zip(original_b, adapted_b, strict=True)
    )
    assert all(np.isfinite(matrix).all() for matrix in (*adapted_a, *adapted_b))
    concentrations_a, concentrations_b = worker._concentrations[1]
    assert all(
        DIRICHLET_MIN_CONCENTRATION <= matrix.min()
        and matrix.max() <= DIRICHLET_MAX_CONCENTRATION
        for matrix in (*concentrations_a, *concentrations_b)
    )

    reloaded = EpisodicMemoryWorker()
    reloaded.configure_profile(1, model._A, model._B)
    persisted_a, persisted_b = reloaded.adapted_matrices(1)
    assert all(
        np.allclose(before, after)
        for before, after in zip(adapted_a, persisted_a, strict=True)
    )
    assert all(
        np.allclose(before, after)
        for before, after in zip(adapted_b, persisted_b, strict=True)
    )

    updated = model.step(
        SensorState().snapshot(),
        adapted_matrices=(persisted_a, persisted_b),
    )
    assert np.isfinite(updated.variational_free_energy)


def test_similarity_query_meets_four_millisecond_gate_for_ten_thousand_traces() -> None:
    query = encode_hypervector(_tick())
    candidates = np.random.default_rng(42).integers(
        0,
        256,
        size=(10_000, PACKED_HYPERVECTOR_BYTES),
        dtype=np.uint8,
    )
    vectors = [
        (index, row.tobytes())
        for index, row in enumerate(candidates)
    ]
    index = build_similarity_index(vectors)
    durations = []
    for _ in range(10):
        started = time.perf_counter()
        similarity, episode_id = indexed_cosine_match(query, vectors, index)
        durations.append((time.perf_counter() - started) * 1000)

    assert np.isfinite(similarity)
    assert episode_id is not None
    assert float(np.percentile(durations, 95)) < 4
