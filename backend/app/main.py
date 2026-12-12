from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import re
import sqlite3
import time
from contextlib import asynccontextmanager, closing
from typing import AsyncIterator

import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from app.cognition import ActiveInferenceModel
from app.affect_state import AffectiveState
from app.api.auth import router as auth_router
from app.api.priors import router as priors_router
from app.curiosity_worker import (
    WikipediaLookupError,
    expand_knowledge_keywords,
    extract_top_keywords,
    list_wikipedia_memories,
    match_knowledge_memories,
    search_duckduckgo_instant,
    search_wikipedia,
    store_user_taught_memory,
    store_wikipedia_memory,
)
from app.nars_reasoner import deduce_causal_implication
from app.reporting.dialogue_manager import (
    derive_expressive_cues,
    select_dialogue_intent,
)
from app.reporting.semantic_parser import parse_question
from app.database import connect, initialize
from app.dreamer import (
    DreamState,
    consolidate_high_surprise_memories,
    list_dream_syntheses,
)
from app.memory import (
    IGNITION_COOLDOWN_SECONDS,
    IGNITION_FREE_ENERGY_THRESHOLD,
    EpisodicMemoryWorker,
    MemoryTick,
    count_aversive_episodes,
    read_history,
)
from app.reporting.reporter import (
    build_evidence_summary,
    build_thought_event,
    explain_state as compose_state_explanation,
    thought_event_signature,
)
from app.graph_store import (
    get_related_knowledge_terms,
    graph_query,
    infer_context,
    learned_corrections,
    record_correction,
    record_world_context,
)
from app.api.schemas import (
    CameraState,
    CognitionPayload,
    MemoryHistoryResponse,
    ProfileSelection,
    StateExplanationResponse,
    TelemetryPayload,
    ThoughtEvent,
    ThoughtLogResponse,
    ThoughtLogEntry,
    WikipediaLookupResponse,
    LearningCorrectionRequest,
    LearningCorrectionResponse,
    ProactiveQuestionEvent,
    SelfOutputEvent,
    TrackpadEvent,
    VisionState,
)
from app.sensors.audio_fft import AudioFFTWorker
from app.sensors.interoception import InteroceptionWorker
from app.sensors.ring_buffer import DropOldestBuffer
from app.sensors.state import SensorState
from app.sensors.webcam import VisionUpdate, WebcamWorker
from app.sensors.vision import store_visual_prototype
from app.sensors.voice_tts import (
    VoiceSynthesisResult,
    build_voice_audio_chunks,
    synthesize_voice_async,
)
from app.self_filter import SelfOutputFilter


logger = logging.getLogger(__name__)
sensor_state = SensorState()
frame_buffer: DropOldestBuffer[np.ndarray] = DropOldestBuffer(maxsize=1)


def on_audio(rms: float, spectrum: list[float], rate_hz: float) -> None:
    sensor_state.update(
        audio_rms=rms,
        audio_spectrum=spectrum,
        audio_rate_hz=rate_hz,
    )


def on_audio_status(available: bool, detail: str) -> None:
    sensor_state.update(audio_available=available, audio_detail=detail)


def on_camera_status(available: bool, detail: str, rate: float) -> None:
    sensor_state.update(
        camera_available=available,
        camera_detail=detail,
        camera_rate=rate,
    )


def on_vision(update: VisionUpdate) -> None:
    sensor_state.update(vision=update)


def on_interoception(update: dict[str, float | bool | None]) -> None:
    sensor_state.update(**update, interoception_updated_at=time.monotonic())


webcam_worker = WebcamWorker(frame_buffer, on_camera_status, on_vision)
audio_worker = AudioFFTWorker(on_audio, on_audio_status)
interoception_worker = InteroceptionWorker(on_interoception)
memory_worker = EpisodicMemoryWorker()
self_output_filter = SelfOutputFilter()


def persist_thought_event(
    profile_id: int,
    event: ThoughtEvent,
    f_value: float | None = None,
    recall_similarity: float | None = None,
    action: str | None = None,
) -> None:
    with closing(connect()) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO thought_log(
                    profile_id,timestamp,trigger,text,f_value,recall_similarity,action
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile_id,
                    event.timestamp,
                    event.trigger,
                    event.text,
                    f_value,
                    recall_similarity,
                    action,
                ),
            )
            connection.execute(
                """
                DELETE FROM thought_log
                WHERE profile_id=? AND id NOT IN (
                    SELECT id FROM thought_log WHERE profile_id=?
                    ORDER BY id DESC LIMIT 20
                )
                """,
                (profile_id, profile_id),
            )


class CognitionRuntime:
    def __init__(self) -> None:
        self._model: ActiveInferenceModel | None = None
        self._latest: CognitionPayload | None = None
        self._task: asyncio.Task[None] | None = None
        self._error: str | None = None
        self._profile_id = 1
        self._previous_f_high = False
        self._last_ignition_at = 0.0
        self._previous_engagement = 0.5
        self._last_thought_at = 0.0
        self._last_thought_signature: tuple[str, ...] | None = None
        self._last_graph_record_at = 0.0
        self._affect_state = AffectiveState()
        self._dream_state = DreamState()
        self._dream_monitor_task: asyncio.Task[None] | None = None
        self._dream_cycle_task: asyncio.Task[None] | None = None
        self._dream_events: asyncio.Queue[ThoughtEvent] = asyncio.Queue(maxsize=8)
        self._dream_event_tasks: set[asyncio.Task[None]] = set()
        self._last_free_energy = 0.0
        self._last_knowledge_topic: dict[int, str] = {}
        self._expansion_tasks: set[asyncio.Task[None]] = set()
        self._voice_subscribers: set[asyncio.Queue[dict[str, object]]] = set()
        self._last_user_activity_at = time.monotonic()
        self._last_proactive_at = 0.0
        self._sad_streak = 0
        self._asked_object_labels: set[str] = set()
        self._pending_curiosity: dict[int, dict[str, str]] = {}
        self._learned_labels_cache: tuple[int, float, dict[str, str]] = (0, 0.0, {})
        self._proactive_voice_enabled = False

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        if self._model is None:
            with closing(connect()) as connection:
                priors = connection.execute(
                    "SELECT curiosity, stress_threshold FROM personality_priors WHERE profile_id = 1"
                ).fetchone()
            if priors is None:
                raise RuntimeError("Default profile priors are unavailable")
            self._model = await asyncio.to_thread(ActiveInferenceModel, *priors)
            memory_worker.configure_profile(1, self._model._A, self._model._B)
            await asyncio.to_thread(self._model.warmup, sensor_state.snapshot())
            self._profile_id = 1
        self._error = None
        self._task = asyncio.create_task(self._run(), name="cognition-loop")
        self._dream_monitor_task = asyncio.create_task(
            self._monitor_dream_state(),
            name="dream-state-monitor",
        )

    async def use_profile(self, profile_id: int, refresh: bool = False) -> None:
        if profile_id == self._profile_id and not refresh:
            return
        with closing(connect()) as connection:
            priors = connection.execute(
                "SELECT curiosity, stress_threshold FROM personality_priors WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
        if priors is None:
            raise ValueError(f"No priors found for profile {profile_id}")
        model = await asyncio.to_thread(ActiveInferenceModel, *priors)
        memory_worker.configure_profile(profile_id, model._A, model._B)
        await asyncio.to_thread(model.warmup, sensor_state.snapshot())
        self._model = model
        self._profile_id = profile_id
        webcam_worker.set_profile_id(profile_id)
        self._latest = None
        self._error = None
        self._previous_f_high = False
        self._last_ignition_at = 0.0
        self._previous_engagement = 0.5
        self._last_thought_at = 0.0
        self._last_thought_signature = None
        self._last_graph_record_at = 0.0
        self._affect_state.reset()
        self._last_free_energy = 0.0

    async def stop(self) -> None:
        tasks = [task for task in (self._task, self._dream_monitor_task) if task is not None]
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._task = None
        self._dream_monitor_task = None
        if self._dream_cycle_task is not None:
            try:
                await asyncio.wait_for(self._dream_cycle_task, timeout=1)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._dream_cycle_task.cancel()
            self._dream_cycle_task = None
        for task in list(self._expansion_tasks):
            task.cancel()
        for task in list(self._expansion_tasks):
            try:
                await task
            except asyncio.CancelledError:
                pass

    def mark_user_activity(self) -> None:
        self._last_user_activity_at = time.monotonic()

    def invalidate_learned_labels(self) -> None:
        self._learned_labels_cache = (0, 0.0, {})

    def _get_learned_labels(self, profile_id: int) -> dict[str, str]:
        cached_pid, cached_at, cached_map = self._learned_labels_cache
        now = time.monotonic()
        if cached_pid == profile_id and now - cached_at < 2.0:
            return cached_map
        _, labels = learned_corrections(profile_id)
        self._learned_labels_cache = (profile_id, now, labels)
        webcam_worker.set_learned_labels(labels)
        return labels

    @staticmethod
    def _apply_learned_labels_to_sensor(
        sensor: dict[str, object],
        labels: dict[str, str],
    ) -> None:
        if not labels:
            return
        vision = sensor.get("vision")
        if not isinstance(vision, dict):
            return
        world = vision.get("world_state")
        if not isinstance(world, dict):
            return
        objects = world.get("objects")
        if not isinstance(objects, list) or not objects:
            return
        updated_objects = []
        changed = False
        for item in objects:
            if not isinstance(item, dict):
                continue
            raw_label = str(item.get("label", ""))
            mapped = labels.get(raw_label.casefold())
            if mapped and mapped != raw_label:
                copy_item = dict(item)
                copy_item["raw_label"] = raw_label
                copy_item["label"] = mapped
                updated_objects.append(copy_item)
                changed = True
            else:
                updated_objects.append(item)
        if changed:
            world = dict(world)
            world["objects"] = updated_objects
            world["object_detail"] = ", ".join(
                f"{obj.get('label', 'object')} {obj.get('position', 'in the scene')} "
                f"({float(obj.get('confidence', 0.0)):.2f})"
                for obj in updated_objects
            )
            vision["world_state"] = world

    def _broadcast_ws_event(self, event_dict: dict[str, object]) -> None:
        for subscriber in list(self._voice_subscribers):
            try:
                subscriber.put_nowait(event_dict)
            except asyncio.QueueFull:
                try:
                    subscriber.get_nowait()
                    subscriber.put_nowait(event_dict)
                except (asyncio.QueueEmpty, asyncio.QueueFull):
                    break

    def evaluate_proactive_question(
        self,
        payload: CognitionPayload,
        recall_similarity: float,
        now: float,
    ) -> ProactiveQuestionEvent | None:
        if (
            self_output_filter.audio_is_self_generated(now)
            or payload.observations.get("audio_obs", 0) >= 2
            or now - self._last_proactive_at < 22.0
        ):
            return None

        world = payload.world_state
        is_sad = world.face_present and (
            world.mouth_corner_state in {"lowered", "frowning"}
            or world.eyebrow_state == "furrowed"
        )
        self._sad_streak = self._sad_streak + 1 if is_sad else 0

        non_person = [
            item for item in world.objects
            if isinstance(item, dict) and str(item.get("label", "")).casefold() != "person"
        ]
        held_item = next((item for item in non_person if item.get("in_hand")), None)
        novel_item = held_item or (non_person[0] if non_person else None)
        novel_label = str(novel_item.get("label", "")).strip() if novel_item else ""

        curiosity_spike = (
            world.unclassified_hand_item
            or (bool(novel_label) and novel_label.casefold() not in self._asked_object_labels)
            or self._sad_streak >= 8
            or recall_similarity >= 0.78
            or payload.global_workspace_ignition
            or payload.variational_free_energy > 3.2
        )
        both_silent = now - self._last_user_activity_at >= 12.0
        if not (curiosity_spike or both_silent):
            return None

        ts = payload.timestamp
        if world.unclassified_hand_item:
            self._last_proactive_at = now
            self._pending_curiosity[self._profile_id] = {
                "reason": "unrecognized_hand_item",
                "topic": "hand object",
                "source_label": "",
            }
            return ProactiveQuestionEvent(
                timestamp=ts,
                question=(
                    f"Huh, I see you holding something in the {world.hand_position} area, "
                    "but it looks unfamiliar—what is that? Tell me so I can learn it."
                ),
                reason="unrecognized_hand_item",
                topic="hand object",
                emotion="curious",
                interjection="huh",
            )

        if novel_label and novel_label.casefold() not in self._asked_object_labels:
            known = match_knowledge_memories(self._profile_id, novel_label, subject_topic=novel_label)
            if not known:
                self._last_proactive_at = now
                self._asked_object_labels.add(novel_label.casefold())
                self._last_knowledge_topic[self._profile_id] = novel_label
                raw_label = str(novel_item.get("raw_label", novel_label)) if novel_item else novel_label
                self._pending_curiosity[self._profile_id] = {
                    "reason": "novel_object",
                    "topic": novel_label,
                    "source_label": raw_label,
                }
                position = str(novel_item.get("position", "in view")) if novel_item else "in view"
                return ProactiveQuestionEvent(
                    timestamp=ts,
                    question=(
                        f"Oh, I spot a {novel_label} {position}! "
                        f"What is special about that {novel_label}—can you tell me?"
                    ),
                    reason="novel_object",
                    topic=novel_label,
                    emotion="curious",
                    interjection="oh",
                )

        if self._sad_streak >= 8:
            self._last_proactive_at = now
            self._sad_streak = 0
            return ProactiveQuestionEvent(
                timestamp=ts,
                question="Hmm... you suddenly look a bit sad or furrowed. Is everything okay?",
                reason="sad_expression",
                topic="mood",
                emotion="warm",
                interjection="hmm",
            )

        if recall_similarity >= 0.78:
            self._last_proactive_at = now
            return ProactiveQuestionEvent(
                timestamp=ts,
                question=(
                    f"Whoa, this scene matches a past surprise episode (similarity {recall_similarity:.2f})—"
                    "did something similar happen earlier?"
                ),
                reason="memory_recall",
                topic="memory",
                emotion="curious",
                interjection="woahh",
            )

        if payload.global_workspace_ignition or payload.variational_free_energy > 3.2:
            self._last_proactive_at = now
            cue = payload.attention_schema.cause_of_focus.replace("_", " ")
            return ProactiveQuestionEvent(
                timestamp=ts,
                question=(
                    f"Woahh, something just spiked my surprise (F={payload.variational_free_energy:.2f}) "
                    f"on {cue}—what was that?"
                ),
                reason="surprise_spike",
                topic=cue,
                emotion="startled",
                interjection="woahh",
            )

        return None

    def mark_self_output(self, channel: str, duration_ms: int) -> None:
        self_output_filter.mark_output(channel, duration_ms)

    async def speak_response(
        self,
        text: str,
        emotion: str = "calm",
        interjection: str = "",
    ) -> VoiceSynthesisResult:
        arousal = float(self._latest.affect.get("arousal", 0.25)) if self._latest else 0.25
        result = await synthesize_voice_async(
            text,
            arousal=arousal,
            emotion=emotion,
            interjection=interjection,
        )
        # Arm corollary discharge for the full utterance so SOMA ignores its own voice
        self.mark_self_output("audio", result.duration_ms + 250)
        for chunk in build_voice_audio_chunks(result):
            self._broadcast_ws_event(chunk)
        return result

    def schedule_knowledge_expansion(
        self,
        profile_id: int,
        base_title: str,
        keywords: list[str],
    ) -> None:
        if not keywords:
            return
        task = asyncio.create_task(
            self._expand_knowledge_background(profile_id, base_title, keywords),
            name=f"expand-knowledge-{profile_id}",
        )
        self._expansion_tasks.add(task)
        task.add_done_callback(self._expansion_tasks.discard)

    async def _expand_knowledge_background(
        self,
        profile_id: int,
        base_title: str,
        keywords: list[str],
    ) -> None:
        def _fetch(query: str) -> dict[str, str]:
            try:
                return search_wikipedia(query)
            except WikipediaLookupError as error:
                fallback = search_duckduckgo_instant(query)
                if fallback is not None:
                    return fallback
                raise error

        try:
            expanded = await asyncio.to_thread(
                expand_knowledge_keywords,
                profile_id,
                base_title,
                keywords,
                _fetch,
            )
        except (OSError, sqlite3.Error, ValueError):
            logger.exception("Background knowledge expansion failed for %s", base_title)
            return
        if expanded:
            await self._publish_dream_event(
                ThoughtEvent(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    trigger="knowledge",
                    text=(
                        f"Explored top concepts from '{base_title}' and stored deeper context for: "
                        + ", ".join(expanded)
                        + "."
                    ),
                ),
                profile_id,
            )

    async def _publish_dream_event(
        self,
        event: ThoughtEvent,
        profile_id: int | None = None,
    ) -> None:
        await asyncio.to_thread(
            persist_thought_event,
            self._profile_id if profile_id is None else profile_id,
            event,
        )
        try:
            self._dream_events.put_nowait(event)
        except asyncio.QueueFull:
            logger.warning("Dream thought queue full; dropping event %s", event.trigger)

    def _schedule_dream_event(self, event: ThoughtEvent) -> None:
        task = asyncio.create_task(
            self._publish_dream_event(event),
            name=f"persist-{event.trigger}-thought",
        )
        self._dream_event_tasks.add(task)
        task.add_done_callback(self._finish_dream_event)

    def _finish_dream_event(self, task: asyncio.Task[None]) -> None:
        self._dream_event_tasks.discard(task)
        try:
            task.result()
        except asyncio.CancelledError:
            return
        except (OSError, sqlite3.Error, RuntimeError):
            logger.exception("Could not persist dream thought event")

    async def _monitor_dream_state(self) -> None:
        while True:
            transition = self._dream_state.update(sensor_state.snapshot())
            now = datetime.now(timezone.utc).isoformat()
            if transition.entered:
                self._schedule_dream_event(ThoughtEvent(
                    timestamp=now,
                    trigger="dream",
                    text="[DREAM] Entered background consolidation after 120 seconds without a person or sensor activity.",
                ))
            if transition.woke:
                self._schedule_dream_event(ThoughtEvent(
                    timestamp=now,
                    trigger="dream_wake",
                    text="[DREAM] Sensory or pointer activity resumed; dream mode exited while any active bounded consolidation finishes.",
                ))
            if transition.synthesis_due and (
                self._dream_cycle_task is None or self._dream_cycle_task.done()
            ):
                profile_id = self._profile_id
                self._dream_cycle_task = asyncio.create_task(
                    self._run_dream_cycle(profile_id),
                    name="dream-consolidation",
                )
            await asyncio.sleep(0.02)

    async def _run_dream_cycle(self, profile_id: int) -> None:
        try:
            synthesis = await asyncio.to_thread(
                consolidate_high_surprise_memories,
                profile_id,
            )
        except (OSError, sqlite3.Error, ValueError, TypeError) as error:
            logger.exception("Dream consolidation failed for profile %s", profile_id)
            self._schedule_dream_event(ThoughtEvent(
                timestamp=datetime.now(timezone.utc).isoformat(),
                trigger="dream_synthesis",
                text=f"[DREAM] Consolidation failed: {error}",
            ))
            return
        await self._publish_dream_event(ThoughtEvent(
            timestamp=synthesis.timestamp,
            trigger="dream_synthesis",
            text=f"[DREAM] {synthesis.summary}",
        ), profile_id)

    async def _run(self) -> None:
        assert self._model is not None
        loop = asyncio.get_running_loop()
        while True:
            started = loop.time()
            try:
                sensor = sensor_state.snapshot()
                if time.monotonic() - sensor["trackpad_updated_at"] > 0.1:
                    sensor["trackpad_velocity"] = 0.0
                learned_labels = await asyncio.to_thread(self._get_learned_labels, self._profile_id)
                self._apply_learned_labels_to_sensor(sensor, learned_labels)
                sensor["self_generated_audio"] = (
                    self_output_filter.audio_is_self_generated()
                )
                sensor["self_generated_motion"] = (
                    self_output_filter.motion_is_self_generated()
                )
                recall = memory_worker.recall_for(self._profile_id)
                adapted_matrices = memory_worker.adapted_matrices(self._profile_id)
                affect = self._affect_state.update(
                    sensor,
                    self._last_free_energy,
                    recall.similarity,
                )
                combined_aversion = 1 - (
                    (1 - recall.bias_strength) * (1 - affect.caution_bias)
                )
                payload = await asyncio.to_thread(
                    self._model.step,
                    sensor,
                    combined_aversion,
                    adapted_matrices,
                    affect.circadian_alertness,
                    affect.metabolic_load,
                )
                self._last_free_energy = payload.variational_free_energy
                payload = payload.model_copy(update={
                    "affect": {
                        "valence": affect.valence,
                        "arousal": affect.arousal,
                        "circadian_alertness": affect.circadian_alertness,
                        "metabolic_load": affect.metabolic_load,
                    },
                })
                elapsed = loop.time() - started
                f_is_high = (
                    payload.variational_free_energy > IGNITION_FREE_ENERGY_THRESHOLD
                )
                now = time.monotonic()
                ignition = (
                    f_is_high
                    and not self._previous_f_high
                    and now - self._last_ignition_at >= IGNITION_COOLDOWN_SECONDS
                )
                self._previous_f_high = f_is_high
                if ignition:
                    self._last_ignition_at = now
                world_dict = payload.world_state.model_dump()
                object_terms = tuple(
                    str(item.get("label", "")).strip()
                    for item in world_dict.get("objects", [])
                    if isinstance(item, dict) and item.get("label")
                )
                memory_worker.submit(
                    MemoryTick(
                        profile_id=self._profile_id,
                        timestamp=payload.timestamp,
                        surprisal=payload.surprisal,
                        variational_free_energy=payload.variational_free_energy,
                        expected_free_energy=payload.expected_free_energy,
                        observations=dict(payload.observations),
                        beliefs={
                            name: tuple(values)
                            for name, values in payload.beliefs.items()
                        },
                        focus_target=payload.attention_schema.focus_target,
                        action=payload.action,
                        ignition=ignition,
                        policy_scores=payload.policy_scores,
                        world_state=world_dict,
                        semantic_terms=object_terms,
                    )
                )
                thought_event = None
                try:
                    thought_event = self._dream_events.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                thought = build_thought_event(
                    payload,
                    recall.similarity,
                    self._previous_engagement,
                )
                if thought is None and thought_event is None:
                    self._last_thought_signature = None
                elif thought is not None and thought_event is None:
                    text, trigger = thought
                    signature = thought_event_signature(
                        payload,
                        recall.similarity,
                        thought,
                    )
                    if (
                        signature != self._last_thought_signature
                        and now - self._last_thought_at >= 3.0
                    ):
                        thought_event = ThoughtEvent(
                            timestamp=payload.timestamp,
                            text=text,
                            trigger=trigger,
                            cooled_down=True,
                        )
                        await asyncio.to_thread(
                            persist_thought_event,
                            self._profile_id,
                            thought_event,
                            payload.variational_free_energy,
                            recall.similarity,
                            payload.action,
                        )
                        self._last_thought_at = now
                        self._last_thought_signature = signature
                self._previous_engagement = float(payload.beliefs["user_engagement"][2])
                if now - self._last_graph_record_at >= 10.0:
                    await asyncio.to_thread(
                        record_world_context,
                        self._profile_id,
                        sensor["vision"].get("world_state", {}),
                        payload.action,
                        float(payload.beliefs["internal_homeostasis"][1]),
                        payload.variational_free_energy,
                    )
                    self._last_graph_record_at = now
                self._latest = payload.model_copy(update={
                    "tick_hz": max(1, int(min(10, round(1 / max(elapsed, 0.1))))),
                    "global_workspace_ignition": ignition,
                    "memory_recall_similarity": recall.similarity,
                    "aversive_recall_active": recall.bias_strength > 0,
                    "memory_lookup_ms": recall.lookup_ms,
                    "thought_event": thought_event,
                })
                if payload.observations.get("audio_obs", 0) >= 2 and not sensor["self_generated_audio"]:
                    self.mark_user_activity()
                proactive = self.evaluate_proactive_question(self._latest, recall.similarity, now)
                if proactive is not None:
                    self._broadcast_ws_event(proactive.model_dump())
                    await asyncio.to_thread(
                        persist_thought_event,
                        self._profile_id,
                        ThoughtEvent(
                            timestamp=proactive.timestamp,
                            trigger="knowledge",
                            text=proactive.question,
                        ),
                        payload.variational_free_energy,
                        recall.similarity,
                        payload.action,
                    )
                    if self._proactive_voice_enabled:
                        await self.speak_response(
                            proactive.question,
                            emotion=proactive.emotion,
                            interjection=proactive.interjection,
                        )
                self._error = None
            except (FloatingPointError, ValueError, RuntimeError) as error:
                logger.exception("Cognition update failed")
                self._error = str(error)
            await asyncio.sleep(max(0, 0.1 - (loop.time() - started)))


cognition_runtime = CognitionRuntime()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    initialize()
    await memory_worker.start()
    webcam_worker.start()
    audio_worker.start()
    interoception_worker.start()
    try:
        await cognition_runtime.start()
        yield
    finally:
        await cognition_runtime.stop()
        await memory_worker.stop()
        webcam_worker.stop()
        audio_worker.stop()
        interoception_worker.stop()


app = FastAPI(title="SOMA-IWMT", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.include_router(auth_router)
app.include_router(priors_router)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/thoughts", response_model=ThoughtLogResponse)
def thought_log(profile_id: int = Query(default=1, ge=1), limit: int = Query(default=20, ge=1, le=20)) -> ThoughtLogResponse:
    with closing(connect()) as connection:
        rows = connection.execute(
            """
            SELECT id,timestamp,trigger,text,f_value,recall_similarity,action
            FROM thought_log
            WHERE profile_id=?
            ORDER BY id DESC
            LIMIT ?
            """,
            (profile_id, limit),
        ).fetchall()
    return ThoughtLogResponse(
        profile_id=profile_id,
        thoughts=[
            ThoughtLogEntry(
                id=int(row[0]),
                timestamp=row[1],
                trigger=row[2],
                text=row[3],
                f_value=float(row[4]) if row[4] is not None else None,
                recall_similarity=float(row[5]) if row[5] is not None else None,
                action=row[6],
            )
            for row in reversed(rows)
        ],
    )


@app.post("/api/learning/correction", response_model=LearningCorrectionResponse)
def learning_correction(request: LearningCorrectionRequest) -> LearningCorrectionResponse:
    learned = record_correction(
        request.profile_id,
        request.question,
        request.answer,
        request.correction,
        request.source_label,
        request.corrected_label,
    )
    cognition_runtime.invalidate_learned_labels()
    message = "Correction stored locally."
    if learned:
        message = f"Correction stored. Future '{request.source_label}' detections will show '{learned}'."
    return LearningCorrectionResponse(
        accepted=True,
        message=message,
        learned_object_label=learned,
    )


@app.get("/api/memory/episodes")
def memory_episodes(profile_id: int = Query(default=1, ge=1), limit: int = Query(default=20, ge=1, le=50)) -> dict:
    with closing(connect()) as connection:
        rows = connection.execute(
            """
            SELECT id,timestamp,ignition,sensor_snapshot,valence
            FROM episodes
            WHERE profile_id=? ORDER BY id DESC LIMIT ?
            """,
            (profile_id, limit),
        ).fetchall()
    episodes = []
    for row in reversed(rows):
        try:
            import json
            snapshot = json.loads(row[3])
        except (json.JSONDecodeError, TypeError):
            snapshot = {}
        episodes.append({
            "id": int(row[0]),
            "timestamp": row[1],
            "free_energy": float(row[2]),
            "valence": float(row[4]),
            "snapshot": snapshot,
        })
    return {"profile_id": profile_id, "episodes": episodes}


@app.get("/api/memory/history", response_model=MemoryHistoryResponse)
def memory_history(
    profile_id: int = Query(default=1, ge=1),
    limit: int = Query(default=180, ge=1, le=300),
) -> MemoryHistoryResponse:
    recall = memory_worker.recall_for(profile_id)
    return MemoryHistoryResponse(
        profile_id=profile_id,
        points=read_history(profile_id, limit),
        aversive_episode_count=count_aversive_episodes(profile_id),
        dropped_samples=memory_worker.dropped_samples,
        last_lookup_ms=recall.lookup_ms,
        last_recall_similarity=recall.similarity,
        worker_error=memory_worker.last_error,
    )


@app.get("/api/memory/explain", response_model=StateExplanationResponse)
async def explain_state(
    question: str = Query(min_length=1, max_length=240),
    profile_id: int = Query(default=1, ge=1),
    speak: bool = Query(default=False),
) -> StateExplanationResponse:
    cognition_runtime.mark_user_activity()
    payload = cognition_runtime._latest
    recall = memory_worker.recall_for(profile_id)
    parsed = parse_question(question)
    graph_context = infer_context(
        profile_id,
        {
            "lighting": payload.world_state.lighting if payload else "unknown",
            "gesture": payload.world_state.hand_gesture if payload else "none",
            "expression": payload.world_state.mouth_corner_state if payload else "neutral",
            "head_direction": payload.world_state.head_direction if payload else "looking away",
        },
    )
    graph_edges = graph_query(
        profile_id,
        (
            "person",
            "startled",
            "heavy_load",
        ),
    )
    corrections, learned_object_labels = learned_corrections(profile_id)

    taught_topic: str | None = None
    if parsed.query_type == "TEACH" and parsed.teach_fact:
        raw_topic = parsed.teach_topic
        pending = cognition_runtime._pending_curiosity.pop(profile_id, None)
        if raw_topic is None or raw_topic.casefold() in {"he", "she", "it", "they", "him", "her", "this", "that"}:
            # Extract noun phrase when user answers "it is a <item>" to a held-item question
            item_match = re.search(
                r"\b(?:it|this|that)\s+is\s+(?:a|an|my|the)?\s*([a-zA-Z0-9][a-zA-Z0-9\s'-]{1,40})",
                parsed.teach_fact,
                flags=re.IGNORECASE,
            )
            if item_match and pending and pending.get("reason") in {"unrecognized_hand_item", "novel_object"}:
                taught_topic = item_match.group(1).strip(" .?!,")
            else:
                taught_topic = (
                    pending.get("topic")
                    if pending and pending.get("topic")
                    else cognition_runtime._last_knowledge_topic.get(profile_id, "User note")
                )
        else:
            taught_topic = raw_topic
        await asyncio.to_thread(store_user_taught_memory, profile_id, taught_topic, parsed.teach_fact)
        hand_crop = webcam_worker.latest_hand_crop()
        visual_bound = False
        if parsed.visual_object_label and hand_crop is not None:
            await asyncio.to_thread(store_visual_prototype, profile_id, taught_topic, hand_crop)
            visual_bound = True
        if pending and pending.get("source_label") and taught_topic:
            await asyncio.to_thread(
                record_correction,
                profile_id,
                question,
                "Visual object curiosity",
                parsed.teach_fact,
                pending["source_label"],
                taught_topic,
            )
            cognition_runtime.invalidate_learned_labels()
        cognition_runtime._last_knowledge_topic[profile_id] = taught_topic
        await asyncio.to_thread(
            persist_thought_event,
            profile_id,
            ThoughtEvent(
                timestamp=datetime.now(timezone.utc).isoformat(),
                trigger="knowledge",
                text=(
                    f"Bound 4,096-D visual prototype + memory for '{taught_topic}'."
                    if visual_bound
                    else f"Locked user-taught memory for '{taught_topic}': {parsed.teach_fact}"
                ),
            ),
        )

    knowledge_matches = match_knowledge_memories(
        profile_id,
        question,
        subject_topic=parsed.subject_topic,
    )
    if not knowledge_matches and parsed.query_type == "KNOWLEDGE" and parsed.subject_topic:
        cognition_runtime._last_knowledge_topic[profile_id] = parsed.subject_topic

    nars = (
        deduce_causal_implication(
            profile_id,
            parsed.cause_cue,
            parsed.target_action,
            payload,
            graph_edges=graph_edges,
        )
        if parsed.has_causal_frame
        else None
    )
    intent = select_dialogue_intent(parsed, payload, knowledge_matches)
    active_knowledge = knowledge_matches if intent == "EXPLAIN_KNOWLEDGE" else []
    if active_knowledge:
        cognition_runtime._last_knowledge_topic[profile_id] = str(active_knowledge[0]["title"])
    related_terms = (
        get_related_knowledge_terms(profile_id, str(active_knowledge[0]["title"]))
        if active_knowledge
        else []
    )
    knowledge_count = len(list_wikipedia_memories(profile_id, limit=50))
    answer = compose_state_explanation(
        payload,
        question,
        profile_id,
        count_aversive_episodes(profile_id),
        recall.similarity,
        graph_context,
        graph_edges,
        corrections,
        learned_object_labels,
        knowledge_matches=active_knowledge,
        nars=nars,
        related_terms=related_terms,
        taught_topic=taught_topic,
        knowledge_count=knowledge_count,
    )
    evidence = build_evidence_summary(
        payload,
        recall.similarity,
        nars=nars,
        knowledge_matches=active_knowledge,
    )
    emotion, interjection = derive_expressive_cues(payload, intent)
    if speak and answer:
        await cognition_runtime.speak_response(answer, emotion=emotion, interjection=interjection)
    return StateExplanationResponse(
        question=question,
        answer=answer,
        evidence=evidence,
        intent=intent,
        nars_statement=f"{nars.statement} (conf: {nars.confidence:.2f})" if nars else None,
        knowledge_title=(
            taught_topic
            if intent == "LEARN_AND_LOCK"
            else active_knowledge[0]["title"]
            if active_knowledge
            else None
        ),
        emotion=emotion,
        interjection=interjection or None,
    )


@app.get("/api/knowledge/search", response_model=WikipediaLookupResponse)
async def knowledge_search(
    query: str = Query(min_length=2, max_length=120),
    profile_id: int = Query(default=1, ge=1),
) -> WikipediaLookupResponse:
    try:
        result = await asyncio.to_thread(search_wikipedia, query)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except WikipediaLookupError as error:
        fallback = await asyncio.to_thread(search_duckduckgo_instant, query)
        if fallback is None:
            raise HTTPException(
                status_code=error.status_code,
                detail=str(error),
            ) from error
        result = fallback
    await asyncio.to_thread(store_wikipedia_memory, profile_id, query, result)
    cognition_runtime._last_knowledge_topic[profile_id] = result["title"]
    top_keywords = extract_top_keywords(query, result["title"], result["summary"], limit=3)
    knowledge_thought = ThoughtEvent(
        timestamp=datetime.now(timezone.utc).isoformat(),
        trigger="knowledge",
        text=(
            f"Learned external context on '{result['title']}' and bound it into 4,096-bit memory"
            + (f" (exploring: {', '.join(top_keywords)})." if top_keywords else ".")
        ),
    )
    await cognition_runtime._publish_dream_event(knowledge_thought, profile_id)
    cognition_runtime.schedule_knowledge_expansion(profile_id, result["title"], top_keywords)
    return WikipediaLookupResponse(**result)


@app.get("/api/memory/dreams")
def dream_syntheses(
    profile_id: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=50),
) -> dict:
    return {
        "profile_id": profile_id,
        "syntheses": list_dream_syntheses(profile_id, limit),
    }


@app.get("/api/memory/knowledge")
def knowledge_memories(
    profile_id: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=50),
) -> dict:
    return {
        "profile_id": profile_id,
        "memories": list_wikipedia_memories(profile_id, limit),
    }


@app.get("/api/telemetry/metrics", response_model=TelemetryPayload)
def telemetry_metrics() -> TelemetryPayload:
    sensor = sensor_state.snapshot()
    vision = sensor["vision"]
    trackpad_velocity = sensor["trackpad_velocity"]
    if time.monotonic() - sensor["trackpad_updated_at"] > 0.1:
        trackpad_velocity = 0.0

    camera_status = "offline"
    if sensor["camera_available"]:
        camera_status = (
            "ready" if vision["mediapipe_available"] else "limited"
        )
    camera = CameraState(
        name="Laptop Webcam",
        detail=vision["detail"] if sensor["camera_available"] else sensor["camera_detail"],
        status=camera_status,
        rate=f'{sensor["camera_rate"]:.0f} FPS',
    )
    microphone = {
        "name": "Laptop Microphone",
        "detail": sensor["audio_detail"],
        "status": "ready" if sensor["audio_available"] else "offline",
        "rate": f'{sensor["audio_rate_hz"]:.0f} Hz' if sensor["audio_available"] else "Unavailable",
    }

    return TelemetryPayload(
        cpu_percent=sensor["cpu_percent"],
        cpu_temperature_c=sensor["cpu_temperature_c"],
        cpu_thermal_stress_proxy=sensor["cpu_thermal_stress_proxy"],
        battery_percent=sensor["battery_percent"],
        battery_charging=sensor["battery_charging"],
        ram_percent=sensor["ram_percent"],
        audio_rms=sensor["audio_rms"],
        audio_spectrum=sensor["audio_spectrum"],
        audio_rate_hz=sensor["audio_rate_hz"],
        microphone=microphone,
        vision=VisionState(**vision),
        trackpad_x=sensor["trackpad_x"],
        trackpad_y=sensor["trackpad_y"],
        trackpad_velocity=trackpad_velocity,
        trackpad_pressure=sensor["trackpad_pressure"],
        cameras=[camera],
    )


@app.get("/api/camera/stream")
def camera_stream() -> StreamingResponse:
    if not webcam_worker.available:
        raise HTTPException(status_code=503, detail="Laptop webcam is unavailable")
    return StreamingResponse(
        webcam_worker.mjpeg_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.websocket("/ws/telemetry")
async def telemetry_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    current_state = sensor_state.snapshot()
    previous_position = (current_state["trackpad_x"], current_state["trackpad_y"])
    previous_time = time.monotonic()
    last_sent = 0.0

    try:
        while True:
            try:
                message = await asyncio.wait_for(websocket.receive_text(), timeout=0.02)
            except asyncio.TimeoutError:
                message = None

            updated = False
            if message is not None:
                try:
                    decoded = json.loads(message)
                    if isinstance(decoded, dict) and decoded.get("type") == "self_output":
                        output_event = SelfOutputEvent.model_validate(decoded)
                        cognition_runtime.mark_self_output(
                            output_event.channel,
                            output_event.duration_ms,
                        )
                        continue
                    event = TrackpadEvent.model_validate(decoded)
                except json.JSONDecodeError:
                    await websocket.send_json({
                        "type": "error",
                        "detail": "Invalid telemetry event JSON",
                        "fields": [],
                    })
                except ValidationError as error:
                    await websocket.send_json({
                        "type": "error",
                        "detail": "Invalid trackpad event",
                        "fields": [item["loc"] for item in error.errors()],
                    })
                else:
                    now = time.monotonic()
                    distance = (
                        (event.x - previous_position[0]) ** 2
                        + (event.y - previous_position[1]) ** 2
                    ) ** 0.5
                    elapsed = max(now - previous_time, 0.001)
                    velocity = distance / elapsed
                    sensor_state.update(
                        trackpad_x=event.x,
                        trackpad_y=event.y,
                        trackpad_velocity=velocity,
                        trackpad_pressure=event.pressure,
                        trackpad_updated_at=now,
                    )
                    cognition_runtime.mark_user_activity()
                    previous_position = (event.x, event.y)
                    previous_time = now
                    updated = True

            now = time.monotonic()
            if updated or now - last_sent >= 0.05:
                await websocket.send_json(telemetry_metrics().model_dump())
                last_sent = now
    except WebSocketDisconnect:
        return


@app.websocket("/stream/cognition")
async def cognition_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    sent_timestamp: str | None = None
    voice_queue: asyncio.Queue[dict[str, object]] = asyncio.Queue(maxsize=32)
    cognition_runtime._voice_subscribers.add(voice_queue)
    try:
        while True:
            try:
                message = await asyncio.wait_for(websocket.receive_text(), timeout=0.05)
            except asyncio.TimeoutError:
                message = None
            if message is not None:
                try:
                    decoded = json.loads(message)
                    if isinstance(decoded, dict) and decoded.get("type") == "voice_pref":
                        cognition_runtime._proactive_voice_enabled = bool(decoded.get("enabled", False))
                        continue
                    selection = ProfileSelection.model_validate(decoded)
                    await cognition_runtime.use_profile(
                        selection.profile_id,
                        refresh=selection.refresh,
                    )
                except json.JSONDecodeError:
                    await websocket.send_json({
                        "type": "error",
                        "detail": "Invalid cognition stream message",
                        "fields": [],
                    })
                except ValidationError as error:
                    await websocket.send_json({
                        "type": "error",
                        "detail": "Invalid cognition stream message",
                        "fields": [item["loc"] for item in error.errors()],
                    })
                except ValueError as error:
                    await websocket.send_json({
                        "type": "error",
                        "detail": str(error),
                    })
            if cognition_runtime._error is not None:
                await websocket.send_json({
                    "type": "error",
                    "detail": cognition_runtime._error,
                })
                await websocket.close(code=1011)
                return
            while not voice_queue.empty():
                await websocket.send_json(voice_queue.get_nowait())
            payload = cognition_runtime._latest
            if payload is not None and payload.timestamp != sent_timestamp:
                await websocket.send_json(payload.model_dump())
                sent_timestamp = payload.timestamp
            await asyncio.sleep(0.05)
    except WebSocketDisconnect:
        return
    finally:
        cognition_runtime._voice_subscribers.discard(voice_queue)
