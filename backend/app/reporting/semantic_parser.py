from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re


ACTION_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("look_away", ("look away", "looked away", "turn away", "turned away", "recoil", "flinch", "avoid")),
    ("emit_curious_chirp", ("chirp", "sound", "beep", "greet")),
    ("enter_soothe_posture", ("soothe", "calm down", "defensive", "posture")),
    ("throttle_low_power", ("throttle", "low power", "slow down", "power save")),
    ("orient_gaze_to_motion", ("look at", "looking at", "orient", "gaze", "track", "stare")),
)

CAUSE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("loud_audio", ("clap", "clapped", "loud", "noise", "bang", "shout", "sound", "audio")),
    ("rapid_motion", ("wave", "waved", "motion", "moved", "approach", "sudden")),
    ("high_load", ("cpu", "hot", "thermal", "battery", "overload", "fatigue", "tired")),
    ("dim_light", ("dark", "dim", "night", "shadow")),
    ("touch", ("touch", "stroke", "tap", "trackpad")),
)

TEACH_PREFIXES = (
    "remember that ",
    "remember ",
    "learn that ",
    "learn ",
    "know that ",
    "actually,",
    "actually ",
    "fyi ",
    "note that ",
    "let me tell you ",
    "i'm telling you ",
)


@dataclass(frozen=True)
class ParsedQuery:
    query_type: str
    target_action: str | None
    cause_cue: str | None
    topic_terms: tuple[str, ...]
    has_causal_frame: bool
    subject_topic: str | None = None
    teach_topic: str | None = None
    teach_fact: str | None = None
    visual_object_label: str | None = None


def _extract_subject_topic(question: str) -> str | None:
    patterns = (
        r"(?:think about|know about|tell me about|explain|define|what is|what's|who is|about)\s+([a-zA-Z0-9][a-zA-Z0-9\s'-]{1,60})",
    )
    cleaned = question.strip().rstrip("?!.")
    for pattern in patterns:
        match = re.search(pattern, cleaned, flags=re.IGNORECASE)
        if match:
            topic = match.group(1).strip(" ?!.,")
            if topic and topic.casefold() not in {"this", "that", "it", "you", "your", "yourself", "me"}:
                return topic
    return None


def _extract_teach_frame(question: str) -> tuple[str | None, str | None, str | None]:
    stripped = " ".join(question.split()).strip()
    lowered = stripped.casefold()
    if "?" in stripped:
        return None, None, None
    question_starters = ("why ", "what ", "how ", "who ", "when ", "where ", "do you ", "can you ", "are you ")
    if lowered.startswith(question_starters):
        return None, None, None

    visual_match = re.match(
        r"^(?:remember\s+(?:this|that)\s+as|this\s+is|that\s+is|that's|it\s+is|it's)\s+(?:a|an|the|my)?\s*([a-zA-Z0-9][a-zA-Z0-9\s'-]{1,40})$",
        stripped,
        flags=re.IGNORECASE,
    )
    if visual_match:
        label = visual_match.group(1).strip(" .?!,")
        if label.casefold() not in {"good", "cool", "nice", "weird", "fine", "okay", "ok", "sad", "happy"}:
            return label, stripped, label

    fact = stripped
    has_explicit_prefix = False
    for prefix in TEACH_PREFIXES:
        if lowered.startswith(prefix):
            fact = stripped[len(prefix):].strip()
            lowered = fact.casefold()
            has_explicit_prefix = True
            break

    fact = re.sub(r"^(?:it's|its)\s+", "it is ", fact, flags=re.IGNORECASE)
    fact = re.sub(r"^(?:that's|thats)\s+", "that is ", fact, flags=re.IGNORECASE)
    copula_match = re.match(
        r"^([a-zA-Z0-9][a-zA-Z0-9\s'-]{1,40}?)\s+(?:is|are|was|were|means|refers to|can|has|have)\s+(.+)$",
        fact,
        flags=re.IGNORECASE,
    )
    if copula_match:
        subject = copula_match.group(1).strip(" ,.")
        if subject.casefold() not in {"there", "here"}:
            return subject, fact, None
    if has_explicit_prefix and fact:
        return None, fact, None
    return None, None, None


def _is_greeting(normalized: str) -> bool:
    tokens = set(re.findall(r"[a-z0-9']+", normalized))
    if tokens.intersection({"hi", "hii", "hello", "helloo", "hey", "heyy", "yo", "sup", "hiya", "greetings"}):
        return True
    return any(phrase in normalized for phrase in ("good morning", "good afternoon", "good evening"))


def _is_wellbeing_query(normalized: str) -> bool:
    return any(
        phrase in normalized
        for phrase in (
            "how are you", "how are u", "how r u", "how u doing", "how you doing",
            "how do you feel", "are you okay", "are you ok", "how is it going", "how's it going",
            "hows it going", "how u",
        )
    )


def _is_activity_query(normalized: str) -> bool:
    return any(
        phrase in normalized
        for phrase in (
            "what are you doing", "what u doing", "what r u doing", "whatcha doing",
            "what's up", "whats up", "what are u doing", "wyd",
        )
    )


def _is_identity_query(normalized: str) -> bool:
    return any(
        phrase in normalized
        for phrase in (
            "who are you", "who r u", "what are you", "what is your name", "what's your name",
            "what can you do", "introduce yourself",
        )
    )


def _is_thanks_or_ack(normalized: str) -> bool:
    cleaned = normalized.strip(" !.?,")
    return cleaned in {"thanks", "thank you", "thx", "cool", "nice", "awesome", "great", "good job", "ok", "okay", "good"}


def parse_question(question: str) -> ParsedQuery:
    normalized = question.casefold().strip()
    teach_topic, teach_fact, visual_object_label = _extract_teach_frame(question)

    if teach_fact is not None:
        query_type = "TEACH"
    elif _is_identity_query(normalized):
        query_type = "IDENTITY"
    elif _is_wellbeing_query(normalized):
        query_type = "WELLBEING"
    elif _is_activity_query(normalized):
        query_type = "ACTIVITY"
    elif _is_greeting(normalized):
        query_type = "GREETING"
    elif _is_thanks_or_ack(normalized):
        query_type = "THANKS"
    elif any(word in normalized for word in ("why", "because", "reason", "cause", "when i")):
        query_type = "WHY"
    elif any(word in normalized for word in ("remember", "recall", "memory", "memories", "episode", "deja vu", "déjà vu")):
        query_type = "MEMORY"
    elif any(word in normalized for word in ("how are you", "feeling", "internal", "cpu", "fatigue", "homeostasis", "free energy")):
        query_type = "STATE"
    elif any(word in normalized for word in ("what is", "what's", "define", "explain", "tell me about", "who is", "think about", "know about")):
        query_type = "KNOWLEDGE"
    else:
        query_type = "WHAT"

    target_action: str | None = None
    for action_name, phrases in ACTION_PATTERNS:
        if any(phrase in normalized for phrase in phrases):
            target_action = action_name
            break

    cause_cue: str | None = None
    for cue_name, phrases in CAUSE_PATTERNS:
        if any(phrase in normalized for phrase in phrases):
            cause_cue = cue_name
            break

    stop_words = {
        "why", "did", "you", "when", "what", "are", "the", "this", "that",
        "how", "about", "tell", "me", "explain", "is", "do", "can", "see",
        "think", "know", "who", "actually", "remember",
    }
    raw_terms = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9-]{2,}", normalized)
    topic_terms = tuple(dict.fromkeys(term for term in raw_terms if term not in stop_words))
    subject_topic = teach_topic or _extract_subject_topic(question)

    has_causal_frame = query_type == "WHY" and (target_action is not None or cause_cue is not None)
    return ParsedQuery(
        query_type=query_type,
        target_action=target_action,
        cause_cue=cause_cue,
        topic_terms=topic_terms,
        has_causal_frame=has_causal_frame,
        subject_topic=subject_topic,
        teach_topic=teach_topic,
        teach_fact=teach_fact,
        visual_object_label=visual_object_label,
    )


def fuzzy_intent_score(normalized: str, samples: tuple[str, ...]) -> float:
    return max(SequenceMatcher(None, normalized, sample).ratio() for sample in samples)
