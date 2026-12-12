from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.api.schemas import CognitionPayload
from app.nars_reasoner import NarsInference
from app.reporting.semantic_parser import ParsedQuery


CAUSE_PHRASES = {
    "loud_audio": "your sudden loud sound or clap",
    "rapid_motion": "rapid visual motion",
    "high_load": "high CPU or thermal load",
    "dim_light": "low room lighting",
    "touch": "rapid trackpad contact",
    "novel_stimulus": "an unexpected sensory change",
}

ACTION_PHRASES = {
    "look_away": "I turned away",
    "orient_gaze_to_motion": "I shifted my gaze",
    "emit_curious_chirp": "I emitted a curious chirp",
    "enter_soothe_posture": "I moved into a soothe posture",
    "throttle_low_power": "I throttled down to conserve power",
    "hold_idle": "I held steady",
    "startle_recoil": "I recoiled briefly",
}


@dataclass(frozen=True)
class DialogueDecision:
    intent: str
    reply: str


def select_dialogue_intent(
    parsed: ParsedQuery,
    payload: CognitionPayload | None,
    knowledge_matches: list[dict[str, Any]],
) -> str:
    if parsed.query_type == "TEACH":
        return "LEARN_AND_LOCK"
    if parsed.query_type in {"GREETING", "WELLBEING", "ACTIVITY", "THANKS", "IDENTITY"}:
        return f"SOCIAL_{parsed.query_type}"
    if parsed.has_causal_frame:
        calm_now = payload is not None and payload.variational_free_energy <= 2.5
        return "EXPLAIN_CAUSE + REASSURE" if calm_now else "EXPLAIN_CAUSE + REGULATE"
    if knowledge_matches and parsed.query_type in {"KNOWLEDGE", "WHAT"}:
        return "EXPLAIN_KNOWLEDGE"
    if parsed.query_type == "KNOWLEDGE" and not knowledge_matches:
        return "EXPRESS_CURIOSITY"
    if parsed.query_type == "MEMORY":
        return "REPORT_MEMORY"
    if parsed.query_type == "STATE":
        return "REPORT_STATE"
    return "REPORT_SCENE"


def derive_expressive_cues(
    payload: CognitionPayload | None,
    intent: str,
) -> tuple[str, str]:
    """Return (emotion_cue, vocal_interjection) synced to POMDP state, affect, and environment."""
    if payload is None:
        return "calm", ""
    free_energy = payload.variational_free_energy
    arousal = float(payload.affect.get("arousal", 0.2))
    metabolic = float(payload.affect.get("metabolic_load", 0.0))
    world = payload.world_state

    if free_energy > 2.5 or payload.observations.get("vision_obs") == 3 or payload.observations.get("audio_obs") == 3:
        return "startled", "woahh"
    if intent == "EXPRESS_CURIOSITY" or payload.action == "emit_curious_chirp":
        return "curious", "huh"
    if intent == "LEARN_AND_LOCK":
        return "warm", "ohh"
    if metabolic > 0.6 or payload.beliefs.get("internal_homeostasis", [1, 0, 0])[1] > 0.55:
        return "fatigued", "hmm"
    if world.face_present and world.mouth_corner_state == "smiling":
        return "playful", "oh"
    if intent.startswith("SOCIAL_") or arousal > 0.45:
        return "curious", "hmm"
    return "calm", ""


def realize_social_reply(
    query_type: str,
    payload: CognitionPayload | None,
    aversive_count: int = 0,
    knowledge_count: int = 0,
) -> str:
    if payload is None:
        return "Hey—my sensors are still warming up right now, give me a moment."

    emotion, interjection = derive_expressive_cues(payload, f"SOCIAL_{query_type}")
    prefix = f"{interjection.capitalize()}, " if interjection and query_type != "GREETING" else ""
    world = payload.world_state
    focus = payload.attention_schema.focus_target.replace("_", " ")
    action = payload.action.replace("_", " ")
    f_val = payload.variational_free_energy
    valence = float(payload.affect.get("valence", 0.0))
    metabolic = float(payload.affect.get("metabolic_load", 0.0))

    env_bits: list[str] = []
    if world.face_present:
        if world.mouth_corner_state == "smiling":
            env_bits.append("I can see you smiling")
        elif world.hand_gesture != "none":
            env_bits.append(f"I notice your {world.hand_gesture.replace('_', ' ')} gesture")
        else:
            env_bits.append(f"I see you {world.head_direction}")
    elif world.objects:
        labels = [str(item.get("label", "")) for item in world.objects[:2] if isinstance(item, dict)]
        labels = [label for label in labels if label]
        if labels:
            env_bits.append(f"I spot {', '.join(labels)} in view")
    if world.lighting not in {"unknown", ""}:
        env_bits.append(f"in {world.lighting}")
    env_clause = f" {' '.join(env_bits)}" if env_bits else ""

    if query_type == "GREETING":
        greet = "Oh, hey!" if emotion in {"playful", "curious"} else "Hey there!"
        if env_clause:
            return (
                f"{greet}{env_clause}. My prediction error is steady at F={f_val:.2f}, "
                f"and I'm currently tuned to {focus}. What's on your mind?"
            )
        return (
            f"{greet} I'm awake and holding steady (F={f_val:.2f}, {action}). "
            "Ask me anything or teach me something new!"
        )

    if query_type == "WELLBEING":
        if emotion == "fatigued" or metabolic > 0.6:
            mood_clause = f"a bit heavy on system load ({metabolic:.0%}), so I'm conserving energy"
        elif emotion == "startled":
            mood_clause = f"still settling after a surprise spike (F={f_val:.2f})"
        elif valence >= 0.15:
            mood_clause = f"feeling pretty good and balanced (F={f_val:.2f}, valence {valence:+.2f})"
        else:
            mood_clause = f"feeling calm and attentive (F={f_val:.2f})"
        return (
            f"{prefix}I'm {mood_clause}.{env_clause + '.' if env_clause else ''} "
            f"I've got {knowledge_count} learned topic(s) and {aversive_count} surprise episode(s) in memory. How are you doing?"
        )

    if query_type == "ACTIVITY":
        return (
            f"{prefix}right now I'm running '{action}' while focusing on {focus} "
            f"(F={f_val:.2f}).{env_clause + '.' if env_clause else ''} "
            "Want to ask about the scene or teach me something?"
        )

    if query_type == "IDENTITY":
        return (
            f"{prefix}I'm SOMA—a local active-inference agent running at ~10 Hz (F={f_val:.2f}). "
            f"I watch through the webcam, listen for acoustic energy, track objects you hold, "
            f"and learn concepts or custom items you teach me ({knowledge_count} stored so far)."
        )

    return (
        f"{prefix}glad to help! I'm keeping my attention on {focus} ({action}, F={f_val:.2f}) "
        "and ready whenever you want to chat or explore a topic."
    )


def realize_causal_reply(
    parsed: ParsedQuery,
    nars: NarsInference,
    payload: CognitionPayload | None,
    intent: str,
) -> str:
    action_key = parsed.target_action or (payload.action if payload else "orient_gaze_to_motion")
    action_clause = ACTION_PHRASES.get(action_key, f"I selected {action_key.replace('_', ' ')}")
    cause_clause = CAUSE_PHRASES.get(nars.antecedent, "a sudden sensory change")

    ep = nars.supporting_episode
    if ep is not None and ep.free_energy >= 2.5:
        surprise_clause = f"spiked my surprise (F={ep.free_energy:.2f}, {nars.statement}, conf {nars.confidence:.2f})"
    else:
        surprise_clause = f"raised my prediction error ({nars.statement}, conf {nars.confidence:.2f})"

    if intent == "EXPLAIN_CAUSE + REASSURE":
        tail = ", though I'm calm now."
    else:
        tail = ", and I am still stabilizing."
    return f"{action_clause} because {cause_clause} {surprise_clause}{tail}"


def _first_sentence(text: str) -> str:
    cleaned = " ".join(text.split()).strip()
    parts = [part.strip() for part in cleaned.split(". ") if part.strip()]
    first = parts[0] if parts else cleaned
    if first and not first.endswith("."):
        first += "."
    return first


def realize_knowledge_reply(
    knowledge_matches: list[dict[str, Any]],
    payload: CognitionPayload | None,
    question: str = "",
    related_terms: list[str] | None = None,
) -> str:
    top = knowledge_matches[0]
    title = str(top["title"])
    user_taught = [item for item in knowledge_matches if str(item.get("query", "")).startswith("user_taught:")]
    wiki_items = [item for item in knowledge_matches if not str(item.get("query", "")).startswith("user_taught:")]

    wiki_gist = _first_sentence(str(wiki_items[0]["summary"])) if wiki_items else ""
    taught_gist = _first_sentence(str(user_taught[0]["summary"])) if user_taught else ""

    asking_opinion = any(phrase in question.casefold() for phrase in ("think about", "opinion", "feel about"))
    clauses: list[str] = []

    if asking_opinion and wiki_gist:
        clauses.append(f"From what I've learned about {title}, {wiki_gist[0].lower() + wiki_gist[1:] if len(wiki_gist) > 1 else wiki_gist}")
    elif wiki_gist:
        clauses.append(f"I know {title} from stored context: {wiki_gist}")

    if taught_gist:
        clauses.append(f"I also remember what you taught me: {taught_gist}")

    if related_terms:
        linked = ", ".join(related_terms[:3])
        clauses.append(f"I've linked related concepts in memory ({linked}).")

    if not taught_gist:
        clauses.append(
            f"Beyond those facts, I don't know why {title} matters to you or any details outside that summary yet—can you tell me so I can lock it in memory?"
        )
    elif payload is not None:
        clauses.append(f"(I'm currently calm at F={payload.variational_free_energy:.2f} and ready to learn more.)")

    return " ".join(clauses)


def realize_curiosity_gap_reply(topic: str) -> str:
    return (
        f"I don't really know about {topic} yet—I don't have stored context for it. "
        f"Can you tell me what {topic} is so I can lock it into memory, or click Wikipedia so I can look it up?"
    )


def realize_teach_reply(topic: str, fact: str) -> str:
    return (
        f"Got it—I've locked that into my memory about {topic}: \"{fact}\". "
        f"What else should I know about {topic}?"
    )
