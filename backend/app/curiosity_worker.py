from __future__ import annotations

import json
import re
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

from app.database import connect
from app.graph_store import record_knowledge_relation
from app.memory import (
    PACKED_HYPERVECTOR_BYTES,
    MemoryTick,
    cosine_similarity_packed,
    encode_hypervector,
)

WIKIPEDIA_TIMEOUT_SECONDS = 2.0
MAX_QUERY_LENGTH = 120
_KEYWORD_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "which", "who", "was",
    "were", "are", "is", "has", "have", "had", "into", "also", "such", "their",
    "his", "her", "its", "one", "two", "first", "series", "written", "story",
    "tells", "about", "been", "being", "they", "them", "when", "where", "while",
    "most", "many", "some", "other", "more", "than", "then", "over", "under",
    "between", "through", "during", "after", "before", "called", "known", "based",
    "japanese", "american", "british", "english", "chinese", "korean", "french",
    "illustrated", "published", "created", "released", "directed", "produced",
}


class WikipediaLookupError(RuntimeError):
    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def search_wikipedia(query: str) -> dict[str, str]:
    cleaned = " ".join(query.split())
    if not 2 <= len(cleaned) <= MAX_QUERY_LENGTH:
        raise ValueError(f"Wikipedia query must be 2–{MAX_QUERY_LENGTH} characters")
    parameters = urlencode({
        "action": "query",
        "generator": "search",
        "gsrsearch": cleaned,
        "gsrlimit": 1,
        "prop": "extracts",
        "exintro": 1,
        "explaintext": 1,
        "format": "json",
    })
    request = Request(
        f"https://en.wikipedia.org/w/api.php?{parameters}",
        headers={"User-Agent": "SOMA-IWMT/1.0 (local cognitive simulation)"},
    )
    try:
        with urlopen(request, timeout=WIKIPEDIA_TIMEOUT_SECONDS) as response:
            data: dict[str, Any] = json.loads(response.read(256_000))
    except HTTPError as error:
        if error.code == 404:
            raise WikipediaLookupError("Wikipedia has no matching article", 404) from error
        raise WikipediaLookupError(f"Wikipedia returned HTTP {error.code}") from error
    except TimeoutError as error:
        raise WikipediaLookupError("Wikipedia lookup timed out", 504) from error
    except URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise WikipediaLookupError("Wikipedia lookup timed out", 504) from error
        raise WikipediaLookupError("Wikipedia lookup failed") from error
    except (json.JSONDecodeError, OSError) as error:
        raise WikipediaLookupError("Wikipedia lookup failed") from error

    pages = data.get("query", {}).get("pages", {})
    if not pages:
        raise WikipediaLookupError("Wikipedia has no matching article", 404)
    page = next(iter(pages.values()))
    title = str(page.get("title", "")).strip()
    extract = str(page.get("extract", "")).strip()
    page_id = page.get("pageid")
    if not title or not extract or not isinstance(page_id, int):
        raise WikipediaLookupError("Wikipedia returned an empty article summary")
    return {
        "title": title,
        "summary": extract[:4000],
        "url": f"https://en.wikipedia.org/?curid={page_id}",
    }


def search_duckduckgo_instant(query: str) -> dict[str, str] | None:
    cleaned = " ".join(query.split())
    if not 2 <= len(cleaned) <= MAX_QUERY_LENGTH:
        return None
    parameters = urlencode({
        "q": cleaned,
        "format": "json",
        "no_html": 1,
        "skip_disambig": 1,
    })
    request = Request(
        f"https://api.duckduckgo.com/?{parameters}",
        headers={"User-Agent": "SOMA-IWMT/1.0 (local cognitive simulation)"},
    )
    try:
        with urlopen(request, timeout=WIKIPEDIA_TIMEOUT_SECONDS) as response:
            data: dict[str, Any] = json.loads(response.read(256_000))
    except (HTTPError, TimeoutError, URLError, json.JSONDecodeError, OSError):
        return None
    abstract = str(data.get("AbstractText", "")).strip()
    heading = str(data.get("Heading", "")).strip() or cleaned
    url = str(data.get("AbstractURL", "")).strip() or "https://duckduckgo.com/"
    if not abstract:
        return None
    return {
        "title": heading,
        "summary": abstract[:4000],
        "url": url,
    }


def search_knowledge_with_fallback(query: str) -> dict[str, str]:
    try:
        return search_wikipedia(query)
    except WikipediaLookupError as wiki_error:
        fallback = search_duckduckgo_instant(query)
        if fallback is not None:
            return fallback
        raise wiki_error


def store_wikipedia_memory(
    profile_id: int,
    query: str,
    article: dict[str, str],
) -> None:
    timestamp = datetime.now(timezone.utc).isoformat()
    terms = tuple(dict.fromkeys(
        re.findall(r"[a-zA-Z0-9][a-zA-Z0-9-]{2,}", f"{query} {article['title']} {article['summary']}")[:48]
    ))
    tick = MemoryTick(
        profile_id=profile_id,
        timestamp=timestamp,
        surprisal=0.0,
        variational_free_energy=0.0,
        expected_free_energy=0.0,
        observations={
            "vision_obs": 0,
            "audio_obs": 0,
            "tactile_obs": 0,
            "interoception_obs": 0,
        },
        beliefs={
            "env_activity": (1.0, 0.0, 0.0),
            "user_engagement": (1.0, 0.0, 0.0),
            "internal_homeostasis": (1.0, 0.0, 0.0),
        },
        focus_target="wikipedia_knowledge",
        action="hold_idle",
        ignition=False,
        world_state={"knowledge_title": article["title"]},
        semantic_terms=terms,
    )
    vector = encode_hypervector(tick)
    with closing(connect()) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO knowledge_memories(
                    profile_id, timestamp, query, title, summary, url, hypervector
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile_id,
                    timestamp,
                    query,
                    article["title"],
                    article["summary"],
                    article["url"],
                    vector,
                ),
            )


def match_knowledge_memories(
    profile_id: int,
    query: str,
    limit: int = 3,
    subject_topic: str | None = None,
) -> list[dict[str, Any]]:
    query_stop_words = {
        "what", "who", "how", "why", "when", "where", "which", "you", "your",
        "think", "about", "know", "tell", "explain", "define", "does", "did",
        "are", "was", "were", "the", "for", "with", "from", "this", "that",
        "and", "can", "could", "would", "please", "feel",
    } | _KEYWORD_STOPWORDS
    raw_terms = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9-]{2,}", query.casefold())
    terms = tuple(dict.fromkeys(term for term in raw_terms if term not in query_stop_words))
    subject_terms = tuple(
        dict.fromkeys(
            term
            for term in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9-]{2,}", (subject_topic or "").casefold())
            if term not in query_stop_words
        )
    )
    if not terms:
        return []
    with closing(connect()) as connection:
        rows = connection.execute(
            """
            SELECT id, timestamp, query, title, summary, url, hypervector
            FROM knowledge_memories
            WHERE profile_id=?
            ORDER BY id DESC
            LIMIT 100
            """,
            (profile_id,),
        ).fetchall()
    if not rows:
        return []

    query_tick = MemoryTick(
        profile_id=profile_id,
        timestamp="",
        surprisal=0.0,
        variational_free_energy=0.0,
        expected_free_energy=0.0,
        observations={"vision_obs": 0, "audio_obs": 0, "tactile_obs": 0, "interoception_obs": 0},
        beliefs={
            "env_activity": (1.0, 0.0, 0.0),
            "user_engagement": (1.0, 0.0, 0.0),
            "internal_homeostasis": (1.0, 0.0, 0.0),
        },
        focus_target="wikipedia_knowledge",
        action="hold_idle",
        ignition=False,
        semantic_terms=terms,
    )
    query_vec = encode_hypervector(query_tick)
    packed_rows = [
        bytes(row[6]) for row in rows if row[6] is not None and len(row[6]) == PACKED_HYPERVECTOR_BYTES
    ]
    hv_scores = (
        cosine_similarity_packed(
            query_vec,
            np.frombuffer(b"".join(packed_rows), dtype=np.uint8).reshape(-1, PACKED_HYPERVECTOR_BYTES),
        ).tolist()
        if packed_rows
        else []
    )

    scored: list[tuple[float, dict[str, Any]]] = []
    hv_idx = 0
    for row in rows:
        hv_score = 0.0
        if row[6] is not None and len(row[6]) == PACKED_HYPERVECTOR_BYTES:
            hv_score = float(hv_scores[hv_idx])
            hv_idx += 1
        haystack = f"{row[2]} {row[3]} {row[4]}".casefold()
        if subject_terms and not any(st in haystack for st in subject_terms):
            continue
        term_hits = sum(1 for term in terms if term in haystack)
        lexical_score = term_hits / len(terms)
        combined = 0.70 * lexical_score + 0.30 * max(0.0, hv_score)
        if term_hits > 0 or hv_score >= 0.72:
            scored.append((
                combined,
                {
                    "id": int(row[0]),
                    "timestamp": row[1],
                    "query": row[2],
                    "title": row[3],
                    "summary": row[4],
                    "url": row[5],
                    "score": round(combined, 3),
                },
            ))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:limit]]


def store_user_taught_memory(
    profile_id: int,
    topic: str,
    fact_text: str,
) -> dict[str, str]:
    clean_topic = " ".join(topic.split()).strip(" .?!,:;") or "User note"
    clean_fact = " ".join(fact_text.split()).strip()
    article = {
        "title": clean_topic[:120],
        "summary": clean_fact[:4000],
        "url": "local://user-taught",
    }
    store_wikipedia_memory(profile_id, f"user_taught:{clean_topic}", article)
    record_knowledge_relation(profile_id, clean_topic, "user_taught", clean_fact[:120], confidence=0.95)
    return article


def extract_top_keywords(
    query: str,
    title: str,
    summary: str,
    limit: int = 3,
) -> list[str]:
    excluded = set(re.findall(r"[a-zA-Z0-9]+", f"{query} {title}".casefold()))
    excluded.update(_KEYWORD_STOPWORDS)

    scores: dict[str, float] = {}
    canonical: dict[str, str] = {}

    # Prefer multi-word capitalized entities (e.g., "Naruto Uzumaki", "Masashi Kishimoto")
    for match in re.finditer(r"\b([A-Z][a-zA-Z0-9'-]+(?:\s+[A-Z][a-zA-Z0-9'-]+){1,2})\b", summary):
        phrase = match.group(1).strip()
        words = [w.casefold() for w in phrase.split()]
        if all(w in excluded for w in words):
            continue
        if len(phrase) < 4:
            continue
        key = phrase.casefold()
        canonical.setdefault(key, phrase)
        scores[key] = scores.get(key, 0.0) + 3.0

    # Also score capitalized single nouns / domain terms (e.g., "Hokage", "Konoha")
    for idx, token in enumerate(re.findall(r"\b[A-Za-z][a-zA-Z0-9'-]{3,}\b", summary)):
        low = token.casefold()
        if low in excluded or len(low) < 4:
            continue
        is_proper = token[0].isupper() and idx > 0
        weight = 1.6 if is_proper else 0.7
        if key_exists := any(low in phrase.split() for phrase in scores):
            _ = key_exists
            weight *= 0.5
        canonical.setdefault(low, token)
        scores[low] = scores.get(low, 0.0) + weight

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    results: list[str] = []
    for key, _ in ranked:
        candidate = canonical[key]
        if any(key in existing.casefold() or existing.casefold() in key for existing in results):
            continue
        results.append(candidate)
        if len(results) >= limit:
            break
    return results


def _has_knowledge_topic(profile_id: int, topic: str) -> bool:
    normalized = topic.strip().casefold()
    with closing(connect()) as connection:
        row = connection.execute(
            """
            SELECT 1 FROM knowledge_memories
            WHERE profile_id=? AND (lower(title)=? OR lower(query)=?)
            LIMIT 1
            """,
            (profile_id, normalized, normalized),
        ).fetchone()
    return row is not None


def expand_knowledge_keywords(
    profile_id: int,
    base_title: str,
    keywords: list[str],
    fetcher: Callable[[str], dict[str, str]] | None = None,
) -> list[str]:
    fetch = fetcher or search_knowledge_with_fallback
    expanded: list[str] = []
    for keyword in keywords[:3]:
        if not keyword or _has_knowledge_topic(profile_id, keyword):
            continue
        try:
            article = fetch(keyword)
        except (WikipediaLookupError, ValueError):
            continue
        if _has_knowledge_topic(profile_id, article["title"]):
            record_knowledge_relation(profile_id, base_title, "related_to", article["title"])
            continue
        store_wikipedia_memory(profile_id, keyword, article)
        record_knowledge_relation(profile_id, base_title, "related_to", article["title"])
        expanded.append(article["title"])
    return expanded


def list_wikipedia_memories(profile_id: int, limit: int = 20) -> list[dict[str, Any]]:
    with closing(connect()) as connection:
        rows = connection.execute(
            """
            SELECT id, timestamp, query, title, summary, url
            FROM knowledge_memories
            WHERE profile_id=? ORDER BY id DESC LIMIT ?
            """,
            (profile_id, limit),
        ).fetchall()
    return [
        {
            "id": int(row[0]),
            "timestamp": row[1],
            "query": row[2],
            "title": row[3],
            "summary": row[4],
            "url": row[5],
        }
        for row in reversed(rows)
    ]
