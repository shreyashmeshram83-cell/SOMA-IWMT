from __future__ import annotations

from contextlib import closing
from datetime import datetime
import hashlib
import time
from typing import Iterable

from app.database import connect


def _key(value: str) -> str:
    return hashlib.sha1(value.casefold().encode("utf-8")).hexdigest()


def _ensure_node(connection, profile_id: int, node_type: str, label: str, confidence: float) -> int:
    node_key = _key(label)
    connection.execute(
        """
        INSERT INTO graph_nodes(profile_id, node_type, node_key, label, confidence)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(profile_id, node_type, node_key) DO UPDATE SET
            confidence = MAX(confidence, excluded.confidence),
            last_seen = datetime('now')
        """,
        (profile_id, node_type, node_key, label, confidence),
    )
    row = connection.execute(
        "SELECT id FROM graph_nodes WHERE profile_id=? AND node_type=? AND node_key=?",
        (profile_id, node_type, node_key),
    ).fetchone()
    return int(row[0])


def _add_edge(connection, profile_id: int, subject_id: int, relation: str, object_id: int) -> None:
    connection.execute(
        """
        INSERT INTO graph_edges(profile_id, subject_id, relation, object_id, weight, evidence_count)
        VALUES (?, ?, ?, ?, 1.0, 1)
        ON CONFLICT(profile_id, subject_id, relation, object_id) DO UPDATE SET
            evidence_count = evidence_count + 1,
            weight = MIN(1.0, weight + 0.08),
            updated_at = datetime('now')
        """,
        (profile_id, subject_id, relation, object_id),
    )


def record_world_context(
    profile_id: int,
    world_state: dict,
    action: str,
    fatigue: float,
    free_energy: float,
    observed_at: str | None = None,
) -> None:
    if observed_at:
        try:
            hour = datetime.fromisoformat(observed_at).astimezone().hour
        except ValueError:
            hour = time.localtime().tm_hour
    else:
        hour = time.localtime().tm_hour
    time_label = "night" if hour >= 21 or hour < 6 else "day"
    labels = [
        ("time", time_label, 1.0),
        ("lighting", str(world_state.get("lighting", "unknown")), 1.0),
        ("gesture", str(world_state.get("hand_gesture", "none")), 1.0),
        ("expression", str(world_state.get("mouth_corner_state", "neutral")), 1.0),
        ("gaze", str(world_state.get("head_direction", "looking away")), 1.0),
        ("action", action, 1.0),
    ]
    if fatigue > 0.6:
        labels.append(("state", "heavy_load", fatigue))
    if free_energy > 2.5:
        labels.append(("state", "startled", free_energy / 4))
    for item in world_state.get("objects", []):
        if isinstance(item, dict) and item.get("label"):
            labels.append(("object", str(item["label"]), float(item.get("confidence", 0))))
    with closing(connect()) as connection:
        with connection:
            nodes = {
                (node_type, label): _ensure_node(connection, profile_id, node_type, label, confidence)
                for node_type, label, confidence in labels
            }
            time_node = nodes.get(("time", time_label))
            if time_node is not None:
                for key, node_id in nodes.items():
                    if key[0] in {"lighting", "gesture", "expression", "gaze", "action", "object", "state"}:
                        _add_edge(connection, profile_id, time_node, "co_occurs_with", node_id)
            action_node = nodes.get(("action", action))
            if action_node is not None:
                for key, node_id in nodes.items():
                    if key[0] == "object":
                        _add_edge(connection, profile_id, node_id, "seen_during", action_node)


def prune_graph_noise(profile_id: int) -> None:
    generic_labels = ("unknown", "none", "neutral", "looking away")
    placeholders = ",".join("?" for _ in generic_labels)
    with closing(connect()) as connection:
        with connection:
            connection.execute(
                f"""
                DELETE FROM graph_edges
                WHERE profile_id=? AND evidence_count=1 AND (
                    subject_id IN (
                        SELECT id FROM graph_nodes
                        WHERE profile_id=? AND lower(label) IN ({placeholders})
                    ) OR object_id IN (
                        SELECT id FROM graph_nodes
                        WHERE profile_id=? AND lower(label) IN ({placeholders})
                    )
                )
                """,
                (
                    profile_id,
                    profile_id,
                    *generic_labels,
                    profile_id,
                    *generic_labels,
                ),
            )
            connection.execute(
                """
                DELETE FROM graph_nodes
                WHERE profile_id=? AND id NOT IN (
                    SELECT subject_id FROM graph_edges WHERE profile_id=?
                    UNION
                    SELECT object_id FROM graph_edges WHERE profile_id=?
                )
                """,
                (profile_id, profile_id, profile_id),
            )


def infer_context(profile_id: int, available_context: dict) -> dict[str, object]:
    keys = {
        str(available_context.get("lighting", "")).casefold(),
        str(available_context.get("gesture", "")).casefold(),
        str(available_context.get("expression", "")).casefold(),
        str(available_context.get("head_direction", "")).casefold(),
    }
    keys.discard("")
    keys.difference_update({
        "unknown",
        "none",
        "neutral",
        "looking away",
        "well-lit room",
    })
    with closing(connect()) as connection:
        rows = connection.execute(
            """
            SELECT sn.node_type, sn.label, rn.node_type, rn.label, e.weight, e.evidence_count
            FROM graph_edges e JOIN graph_nodes sn ON sn.id=e.subject_id
            JOIN graph_nodes rn ON rn.id=e.object_id
            WHERE e.profile_id=? AND e.relation='co_occurs_with'
            ORDER BY e.weight DESC, e.evidence_count DESC LIMIT 20
            """,
            (profile_id,),
        ).fetchall()
    evidence: dict[str, float] = {}
    evidence_labels: dict[str, str] = {}
    for subject_type, subject_label, object_type, object_label, weight, count in rows:
        pair = {subject_label.casefold(), object_label.casefold()}
        if keys.intersection(pair):
            target = object_label if subject_label.casefold() in keys else subject_label
            target_type = object_type if subject_label.casefold() in keys else subject_type
            evidence[target] = evidence.get(target, 0) + float(weight) * (1 + min(int(count), 10) / 10)
            evidence_labels[target] = target_type
    ranked = sorted(evidence, key=evidence.get, reverse=True)
    if not ranked:
        return {"available": False, "likely_context": "no matching relational context"}
    return {
        "available": True,
        "likely_context": ranked[0],
        "confidence": round(min(1.0, evidence[ranked[0]] / 3), 2),
        "support": evidence_labels.get(ranked[0], "context"),
    }


def graph_query(profile_id: int, terms: Iterable[str]) -> list[dict[str, object]]:
    normalized = [term.casefold() for term in terms]
    if not normalized:
        return []
    placeholders = ",".join("?" for _ in normalized)
    with closing(connect()) as connection:
        rows = connection.execute(
            f"""
            SELECT sn.label,e.relation,rn.label,e.weight,e.evidence_count
            FROM graph_edges e JOIN graph_nodes sn ON sn.id=e.subject_id
            JOIN graph_nodes rn ON rn.id=e.object_id
            WHERE e.profile_id=? AND (
                lower(sn.label) IN ({placeholders}) OR lower(rn.label) IN ({placeholders})
            )
            ORDER BY e.weight DESC,e.evidence_count DESC LIMIT 12
            """,
            (profile_id, *normalized, *normalized),
        ).fetchall()
    return [{"subject": s, "relation": r, "object": o, "weight": float(w), "evidence_count": int(c)} for s, r, o, w, c in rows]


def record_correction(
    profile_id: int,
    question: str,
    answer: str,
    correction: str,
    source_label: str | None,
    corrected_label: str | None,
) -> str | None:
    learned = None
    with closing(connect()) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO learning_corrections(
                    profile_id,question,answer,correction,object_label,source_label,
                    confidence
                ) VALUES (?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    profile_id,
                    question,
                    answer,
                    correction,
                    corrected_label,
                    source_label,
                ),
            )
            if source_label and corrected_label:
                source = source_label.strip().casefold()
                corrected = corrected_label.strip().casefold()
                connection.execute(
                    """
                    INSERT INTO learned_object_labels(
                        profile_id,source_label,corrected_label,evidence_count,confidence
                    ) VALUES (?, ?, ?, 1, 1)
                    ON CONFLICT(profile_id,source_label) DO UPDATE SET
                        corrected_label=excluded.corrected_label,
                        evidence_count=evidence_count+1,
                        confidence=MIN(1,evidence_count/5),
                        updated_at=datetime('now')
                    """,
                    (profile_id, source, corrected),
                )
                learned = corrected
    return learned


def learned_corrections(profile_id: int) -> tuple[list[dict[str, str]], dict[str, str]]:
    with closing(connect()) as connection:
        correction_rows = connection.execute(
            """
            SELECT question,answer,correction
            FROM learning_corrections
            WHERE profile_id=? ORDER BY id DESC LIMIT 20
            """,
            (profile_id,),
        ).fetchall()
        label_rows = connection.execute(
            """
            SELECT source_label,corrected_label
            FROM learned_object_labels
            WHERE profile_id=? ORDER BY evidence_count DESC, confidence DESC LIMIT 100
            """,
            (profile_id,),
        ).fetchall()
    corrections = [
        {"question": row[0], "answer": row[1], "correction": row[2]}
        for row in correction_rows
    ]
    labels = {row[0].casefold(): row[1].casefold() for row in label_rows}
    return corrections, labels


def record_knowledge_relation(
    profile_id: int,
    subject_label: str,
    relation: str,
    object_label: str,
    confidence: float = 0.9,
) -> None:
    subject = subject_label.strip()
    obj = object_label.strip()
    if not subject or not obj or subject.casefold() == obj.casefold():
        return
    with closing(connect()) as connection:
        with connection:
            subject_id = _ensure_node(connection, profile_id, "concept", subject, confidence)
            object_id = _ensure_node(connection, profile_id, "concept", obj, confidence)
            _add_edge(connection, profile_id, subject_id, relation, object_id)


def get_related_knowledge_terms(profile_id: int, topic: str, limit: int = 5) -> list[str]:
    normalized = topic.strip().casefold()
    if not normalized:
        return []
    with closing(connect()) as connection:
        rows = connection.execute(
            """
            SELECT sn.label, e.relation, rn.label
            FROM graph_edges e
            JOIN graph_nodes sn ON sn.id = e.subject_id
            JOIN graph_nodes rn ON rn.id = e.object_id
            WHERE e.profile_id = ?
              AND sn.node_type = 'concept'
              AND (lower(sn.label) LIKE ? OR lower(rn.label) LIKE ?)
            ORDER BY e.weight DESC, e.evidence_count DESC
            LIMIT ?
            """,
            (profile_id, f"%{normalized}%", f"%{normalized}%", limit),
        ).fetchall()
    related: list[str] = []
    for subj, _rel, obj in rows:
        candidate = obj if normalized in subj.casefold() else subj
        if candidate.casefold() != normalized and candidate not in related:
            related.append(candidate)
    return related
