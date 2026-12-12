from __future__ import annotations

from typing import Any, Iterable
from difflib import SequenceMatcher

from app.api.schemas import CognitionPayload
from app.nars_reasoner import NarsInference, deduce_causal_implication
from app.reporting.dialogue_manager import (
    derive_expressive_cues,
    realize_causal_reply,
    realize_curiosity_gap_reply,
    realize_knowledge_reply,
    realize_social_reply,
    realize_teach_reply,
    select_dialogue_intent,
)
from app.reporting.semantic_parser import parse_question


INTENT_ALIASES = {
    "VISION_OBJECTS": (
        "what", "objects", "object", "see", "room", "around", "laptop",
        "phone", "cup", "chair", "bottle", "book", "person", "doing", "right now",
        "hold", "held", "holding", "charger", "charging cable", "adapter",
        "cable", "identify", "what is this", "what's this", "what is that",
        "what's that", "this object", "looks weird", "weird",
    ),
    "USER_EXPRESSION": (
        "expression", "face", "mouth", "smiling", "frown", "eyebrow",
        "brow", "gaze", "looking", "gesture", "hand", "sad", "happy",
    ),
    "INTERNAL_STATE": (
        "internal", "fatigue", "fatigued", "cpu", "load", "tired",
        "homeostasis", "surprisal", "free energy", "state",
    ),
    "MEMORY_RECALL": (
        "memory", "memories", "recall", "episode", "remember",
        "deja vu", "déjà vu", "aversive", "scary",
    ),
    "CAUSAL_WHY": (
        "why", "cause", "reason", "because", "chosen", "choose",
        "policy", "action", "posture",
    ),
}


def route_intents(question: str) -> list[str]:
    normalized = question.casefold()
    routed = [
        intent
        for intent, aliases in INTENT_ALIASES.items()
        if any(alias in normalized for alias in aliases)
    ]
    if not routed:
        samples = {
            "VISION_OBJECTS": ("objects in the room", "what do you see"),
            "USER_EXPRESSION": ("what is the user doing", "face and gesture"),
            "INTERNAL_STATE": ("how are you feeling", "cpu load"),
            "MEMORY_RECALL": ("what do you remember", "past episodes"),
            "CAUSAL_WHY": ("why did you choose that", "what policy caused it"),
        }
        scores = {
            intent: max(
                SequenceMatcher(None, normalized, sample).ratio()
                for sample in samples_list
            )
            for intent, samples_list in samples.items()
        }
        if max(scores.values()) >= 0.48:
            routed = [max(scores, key=scores.get)]
    return routed


def band_recall_similarity(similarity: float) -> str:
    if similarity < 0.45:
        return "unfamiliar"
    if similarity < 0.78:
        return "faint deja vu"
    return "sharp aversive recall"


def band_free_energy(value: float) -> str:
    return "startled" if value > 2.5 else "settled"


def band_fatigue(fatigue: float) -> str:
    return "heavy load" if fatigue > 0.6 else "manageable load"


def _qualitative_policy(payload: CognitionPayload) -> str:
    expected = payload.policy_scores
    lowest_name = min(expected, key=expected.get)
    return lowest_name.replace("_", " ")


def build_evidence_summary(
    payload: CognitionPayload | None,
    recall_similarity: float,
    nars: NarsInference | None = None,
    knowledge_matches: list[dict[str, Any]] | None = None,
) -> list[str]:
    if payload is None:
        return ["No live cognition snapshot was available for this answer."]
    focus = payload.attention_schema.focus_target.replace("_", " ")
    evidence = [
        f"Live policy: {payload.action.replace('_', ' ')}; F={payload.variational_free_energy:.2f}, G={payload.expected_free_energy:.2f}.",
        f"Attention focus: {focus} ({payload.attention_schema.focus_intensity:.2f} salience).",
        f"Memory recall similarity: {recall_similarity:.3f}.",
    ]
    objects = [str(item.get("label", "")) for item in payload.world_state.objects]
    objects = [label for label in objects if label]
    if objects:
        evidence.append(f"Vision labels: {', '.join(objects[:5])}.")
    else:
        evidence.append("Vision object list: no detected objects in the current snapshot.")
    if payload.sensory_precision:
        precision = ", ".join(
            f"{name.replace('_obs', '')} {value:.2f}"
            for name, value in payload.sensory_precision.items()
        )
        evidence.append(f"Sensor precision weights: {precision}.")
    if payload.affect:
        evidence.append(
            "Affect estimate: "
            f"valence {payload.affect.get('valence', 0):.2f}, "
            f"arousal {payload.affect.get('arousal', 0):.2f}, "
            f"metabolic load {payload.affect.get('metabolic_load', 0):.2f}."
        )
    if nars is not None:
        evidence.append(
            f"NARS causal deduction: {nars.statement} "
            f"(freq {nars.frequency:.2f}, conf {nars.confidence:.2f})."
        )
    if knowledge_matches:
        top = knowledge_matches[0]
        evidence.append(
            f"Wikipedia knowledge match: {top['title']} (relevance {top.get('score', 0):.2f})."
        )
    return evidence


def _is_holding_question(question: str) -> bool:
    normalized = question.casefold()
    return any(
        phrase in normalized
        for phrase in ("hold", "holding", "held", "in my hand", "in your hand")
    )


def _is_charger_question(question: str) -> bool:
    normalized = question.casefold()
    return any(phrase in normalized for phrase in ("charger", "charging cable", "power adapter"))


def explain_state(
    payload: CognitionPayload | None,
    question: str,
    profile_id: int,
    aversive_episode_count: int,
    recall_similarity: float,
    graph_context: dict[str, object] | None = None,
    graph_edges: list[dict[str, object]] | None = None,
    corrections: list[dict[str, str]] | None = None,
    learned_object_labels: dict[str, str] | None = None,
    knowledge_matches: list[dict[str, Any]] | None = None,
    nars: NarsInference | None = None,
    related_terms: list[str] | None = None,
    taught_topic: str | None = None,
    knowledge_count: int = 0,
) -> str:
    if payload is None:
        return "I do not have a fresh cognitive state yet."

    parsed = parse_question(question)
    intents = route_intents(question)

    if parsed.query_type == "TEACH" and parsed.teach_fact:
        return realize_teach_reply(taught_topic or parsed.teach_topic or "that topic", parsed.teach_fact)

    if parsed.query_type in {"GREETING", "WELLBEING", "ACTIVITY", "THANKS", "IDENTITY"}:
        return realize_social_reply(
            parsed.query_type,
            payload,
            aversive_count=aversive_episode_count,
            knowledge_count=knowledge_count,
        )

    if parsed.has_causal_frame:
        resolved_nars = nars or deduce_causal_implication(
            profile_id,
            parsed.cause_cue,
            parsed.target_action,
            payload,
            graph_edges=graph_edges,
        )
        dialogue_intent = select_dialogue_intent(parsed, payload, knowledge_matches or [])
        return realize_causal_reply(parsed, resolved_nars, payload, dialogue_intent)

    explicit_sensor_words = (
        "see", "object", "objects", "hold", "holding", "hand", "camera", "room",
        "face", "mouth", "expression", "smiling", "frown", "eyebrow", "brow", "gaze", "gesture",
        "internal", "fatigue", "cpu", "load", "homeostasis", "surprisal", "free energy",
        "memory", "memories", "recall", "episode", "remember",
    )
    if knowledge_matches and (
        not intents
        or parsed.query_type == "KNOWLEDGE"
        or not any(word in question.casefold() for word in explicit_sensor_words)
    ):
        return realize_knowledge_reply(
            knowledge_matches,
            payload,
            question=question,
            related_terms=related_terms,
        )

    if parsed.query_type == "KNOWLEDGE" and not knowledge_matches and not any(
        word in question.casefold() for word in explicit_sensor_words
    ):
        topic = parsed.subject_topic or (
            " ".join(parsed.topic_terms[:3]) if parsed.topic_terms else "that"
        )
        return realize_curiosity_gap_reply(topic)

    if not intents:
        return (
            "I could not match that question to the information I can report. "
            "Ask me about the current visual scene, face or hand cues, internal "
            "state, stored memory, or the policy and evidence behind an action."
        )
    sentences: list[str] = []

    world = payload.world_state
    if corrections and "VISION_OBJECTS" not in intents:
        question_key = question.casefold().strip()
        for item in corrections:
            stored = item["question"].casefold().strip()
            score = SequenceMatcher(None, question_key, stored).ratio()
            if score >= 0.82 or (
                len(stored) >= 8
                and stored in question_key
            ):
                return item["correction"]
    if "what happens" in question.casefold() or "sudden loud" in question.casefold():
        supporting = (graph_edges or [])[:3]
        if supporting:
            evidence = "; ".join(
                f"{edge['subject']} {edge['relation']} {edge['object']} "
                f"(weight {edge['weight']:.2f})"
                for edge in supporting
            )
            sentences.append(
                "Counterfactual: based on graph evidence, a sudden loud sound would raise "
                "startle or heavy-load context and likely favor a soothe or throttle recovery "
                f"trajectory. Recorded evidence: {evidence}."
            )
        else:
            sentences.append(
                "Counterfactual: a sudden loud sound would raise the audio-startle observation "
                "and likely select a soothe or throttle recovery trajectory. "
                "No matching causal edge is recorded yet."
            )
    if "night" in question.casefold() or "quiet down" in question.casefold():
        sentences.append(
            "Counterfactual: dim nighttime context is associated with lower activity "
            "and a soothing, lower-arousal trajectory when matching graph evidence exists."
        )
    if "VISION_OBJECTS" in intents:
        live_descriptions = []
        if world.face_present:
            live_descriptions.append("one visible face")
        objects = [item for item in world.objects if isinstance(item, dict)]
        if objects:
            labels = learned_object_labels or {}
            descriptions = [
                (
                    f"{labels.get(str(item.get('label', '')).casefold(), str(item.get('label', 'object')))} "
                    f"{item.get('position', 'in the scene')} "
                    f"(confidence {float(item.get('confidence', 0.0)):.2f})"
                )
                for item in objects
            ]
            if _is_holding_question(question):
                held_objects = [
                    description
                    for item, description in zip(objects, descriptions)
                    if item.get("in_hand") is True
                    or item.get("position") == "in your hand"
                ]
                if held_objects:
                    sentences.append("I detect " + ", ".join(held_objects[:3]) + ".")
                else:
                    nearby = [
                        description
                        for item, description in zip(objects, descriptions)
                        if item.get("position") == "near your hand"
                    ]
                    if nearby:
                        sentences.append(
                            "I cannot confirm that you are holding it, but I detect "
                            + ", ".join(nearby[:3])
                            + "."
                        )
                    else:
                        sentences.append(
                            "I cannot confidently tell what you are holding. I can see "
                            + ", ".join(descriptions[:3])
                            + "."
                        )
            elif _is_charger_question(question) and not any(
                "charger" in description.casefold()
                or "power adapter" in description.casefold()
                or "charging cable" in description.casefold()
                for description in descriptions
            ):
                sentences.append(
                    "I cannot confirm that an object is a charger. The pretrained detector "
                    "has no dedicated charger category. I can currently identify "
                    + ", ".join(descriptions[:3])
                    + "."
                )
            else:
                live_descriptions.extend(descriptions[:5])
                body = "I currently observe " + ", ".join(live_descriptions) + "."
                if world.hand_gesture != "none":
                    body += f" Your detected hand gesture is {world.hand_gesture} in the {world.hand_position} area."
                sentences.append(body)
        elif world.unclassified_hand_item:
            sentences.append(
                f"Huh, I see something in your hand in the {world.hand_position} area, "
                "but it looks unfamiliar to my object detector—what is that? "
                "Tell me (like 'it is a ...') so I can lock it into memory."
            )
        elif world.hand_gesture != "none":
            sentence = (
                "I cannot identify a confident room object, but your hand gesture is "
                f"{world.hand_gesture} in the {world.hand_position} area."
            )
            if _is_charger_question(question):
                sentence += " The pretrained detector has no dedicated charger category."
            elif _is_holding_question(question):
                sentence += " I cannot confirm what object, if any, is in your hand."
            sentences.append(sentence)
        elif _is_charger_question(question):
            sentences.append(
                "I cannot confirm a charger from the current camera frame. "
                "The pretrained detector has no dedicated charger category."
            )
        elif _is_holding_question(question):
            detail = world.object_detail.strip()
            status = f" Vision status: {detail}." if detail else ""
            sentences.append(
                "I cannot identify an object in your hand from the current camera frame."
                + status
            )
        elif any(term in question.casefold() for term in ("person", "people", "doing", "activity")):
            sentences.append(
                "I cannot determine the person's current action from the latest confident visual observations."
            )
        else:
            detail = world.object_detail.strip()
            status = f" Vision status: {detail}." if detail else ""
            sentences.append("I have not received a confident room-object detection." + status)

    if "USER_EXPRESSION" in intents:
        face_description = "I do not see a face confidently."
        if world.face_present:
            sad_cue = (
                " You appear a bit sad or furrowed right now."
                if world.mouth_corner_state in {"lowered", "frowning"}
                or world.eyebrow_state == "furrowed"
                else ""
            )
            face_description = (
                f"I see the user's mouth {world.mouth_state}, "
                f"the mouth corners look {world.mouth_corner_state}, "
                f"and the eyebrows look {world.eyebrow_state}. "
                f"The head appears {world.head_direction}."
                + sad_cue
            )
            if world.hand_gesture != "none":
                face_description += (
                    f" The hand gesture is {world.hand_gesture}"
                    f" in the {world.hand_position} area."
                )
        sentences.append(face_description)

    if "INTERNAL_STATE" in intents:
        fatigue = payload.beliefs["internal_homeostasis"][1]
        free_energy_state = band_free_energy(payload.variational_free_energy)
        fatigue_state = band_fatigue(fatigue)
        sentences.append(
            f"I am in a {free_energy_state} free-energy state "
            f"with {fatigue_state}; my focus is on "
            f"{payload.attention_schema.focus_target.replace('_', ' ')}."
        )

    if "MEMORY_RECALL" in intents:
        recall_state = band_recall_similarity(recall_similarity)
        sentences.append(
            f"I have {aversive_episode_count} aversive episode(s) for this profile. "
            f"The current recall feels {recall_state} "
            f"(similarity {recall_similarity:.3f})."
        )

    if "CAUSAL_WHY" in intents:
        lowest_policy = _qualitative_policy(payload)
        lowest_policy_key = min(payload.policy_scores, key=payload.policy_scores.get)
        lowest_policy_score = payload.policy_scores[lowest_policy_key]
        world_cause = payload.attention_schema.cause_of_focus.replace("_", " ")
        sentences.append(
            f"The model selected {payload.action.replace('_', ' ')}. "
            f"Its strongest attention cue is {world_cause}. Among the bounded "
            f"candidate policies, {lowest_policy} has the lowest expected free "
            f"energy (G={lowest_policy_score:.3f}). The planned steps are "
            + " -> ".join(payload.policy_trajectory)
            + f". Current variational free energy is F={payload.variational_free_energy:.3f} "
            f"and surprisal is {payload.surprisal:.3f}. This is a deterministic summary "
            "of model values, not human-style reasoning."
        )

    if graph_context and graph_context.get("available"):
        sentences.append(
            f"Relational context suggests {graph_context['likely_context']} "
            f"(confidence {graph_context['confidence']:.2f})."
        )

    return " ".join(sentences)


def build_thought_event(
    payload: CognitionPayload,
    recall_similarity: float,
    previous_engagement: float | None,
) -> tuple[str, str] | None:
    engagement = payload.beliefs["user_engagement"]
    current_engagement = engagement[2]
    best_policy = min(payload.policy_scores, key=payload.policy_scores.get)
    best_policy_score = payload.policy_scores[best_policy]
    selected_action = payload.action.replace("_", " ")
    focus_cue = payload.attention_schema.cause_of_focus.replace("_", " ")
    policy_note = (
        f"The selected action is {selected_action}; "
        f"{best_policy.replace('_', ' ')} has the lowest expected free energy "
        f"(G={best_policy_score:.2f})."
    )
    engagement_drop = (
        previous_engagement is not None
        and previous_engagement - current_engagement > 0.20
    )
    if payload.variational_free_energy > 2.5:
        cue_token = payload.attention_schema.cause_of_focus
        return (
            f"Prediction mismatch is elevated (F={payload.variational_free_energy:.2f}, "
            f"above 2.50; <{cue_token} =/> {payload.action}>). "
            f"The strongest attention cue is {focus_cue}. {policy_note} "
            "F is a model metric, not a human feeling.",
            "free_energy",
        )
    if recall_similarity > 0.65:
        return (
            f"A stored episode partially matches this input "
            f"(similarity={recall_similarity:.2f}). Similarity is not proof that the "
            f"current scene is the same. {policy_note}",
            "recall",
        )
    if engagement_drop:
        assert previous_engagement is not None
        return (
            f"The interaction belief fell from {previous_engagement:.2f} to "
            f"{current_engagement:.2f}; this is a model estimate, not a conclusion "
            f"about intent. The strongest attention cue is {focus_cue}. {policy_note}",
            "engagement_drop",
        )
    return None


def thought_event_signature(
    payload: CognitionPayload,
    recall_similarity: float,
    thought_event: tuple[str, str],
) -> tuple[str, ...]:
    _, trigger = thought_event
    if trigger == "free_energy":
        trigger_band = "high"
    elif trigger == "recall":
        trigger_band = "strong" if recall_similarity >= 0.78 else "partial"
    else:
        trigger_band = f"{payload.beliefs['user_engagement'][2]:.1f}"
    return (
        trigger,
        payload.action,
        payload.attention_schema.focus_target,
        trigger_band,
    )
