"""Tiered, temporal, graph-linked memory.

Clean-room synthesis of mechanisms popularised by mem0 (fact extraction and
update-on-conflict), Letta/MemGPT (core / recall / archival tiers) and Zep
(temporal validity + entity graph).  No third-party code, no dependencies:
retrieval is TF-IDF cosine over an inverted index built on the fly.
"""
from __future__ import annotations

import json
import math
import re
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

_TOKEN = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")
_STOP = {"the", "a", "an", "is", "are", "to", "of", "and", "in", "on", "for",
         "with", "that", "this", "it", "i", "you", "we", "my", "me"}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class MemoryItem:
    content: str
    kind: str = "episodic"          # core | episodic | semantic | procedural
    key: Optional[str] = None       # stable fact key, e.g. "user.city"
    importance: float = 0.5         # 0..1
    tags: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    source: str = "user"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: float = field(default_factory=time.time)
    valid_from: float = field(default_factory=time.time)
    valid_to: Optional[float] = None
    superseded_by: Optional[str] = None
    access_count: int = 0

    @property
    def active(self) -> bool:
        return self.valid_to is None and self.superseded_by is None


class MemoryStore:
    """A small but honest memory kernel.

    - Conflict update: adding an item with an existing ``key`` supersedes the
      old fact instead of piling up contradictions (mem0-style).
    - Temporal validity: superseded items stay queryable ``at_time=`` a past
      moment (Zep-style), they are never silently deleted.
    - Entity graph: items sharing an entity are neighbours.
    - Decay: retrieval score blends relevance, importance and recency.
    """

    KINDS = ("core", "episodic", "semantic", "procedural")

    def __init__(self) -> None:
        self._items: dict[str, MemoryItem] = {}
        self._edges: dict[str, set[str]] = defaultdict(set)

    # -- write -------------------------------------------------------------
    def add(self, content: str, *, kind: str = "episodic",
            key: Optional[str] = None, importance: float = 0.5,
            tags: Iterable[str] = (), entities: Iterable[str] = (),
            source: str = "user", now: Optional[float] = None) -> MemoryItem:
        if kind not in self.KINDS:
            raise ValueError(f"kind must be one of {self.KINDS}")
        if not content.strip():
            raise ValueError("content must not be empty")
        now = time.time() if now is None else now
        item = MemoryItem(content=content.strip(), kind=kind, key=key,
                          importance=max(0.0, min(1.0, importance)),
                          tags=list(tags), entities=list(entities),
                          source=source, created_at=now, valid_from=now)
        if key:
            for old in self._items.values():
                if old.key == key and old.active:
                    old.valid_to = now
                    old.superseded_by = item.id
        self._items[item.id] = item
        for other in self._items.values():
            if other.id != item.id and set(other.entities) & set(item.entities):
                self._edges[item.id].add(other.id)
                self._edges[other.id].add(item.id)
        return item

    def remember(self, text: str, **kw) -> list[MemoryItem]:
        """Heuristic fact extraction from a plain sentence (mem0-style).

        Recognises ``remember that ...``, ``my X is Y`` and ``I prefer/like Y``
        and stores them as keyed semantic facts; anything else is episodic.
        """
        low = text.strip()
        m = re.match(r"(?i)remember(?: that)?[:,]?\s+(.+)", low)
        if m:
            return [self.add(m.group(1), kind="semantic", importance=0.8, **kw)]
        m = re.match(r"(?i)my (\w+(?: \w+)?) is (.+)", low)
        if m:
            key = "user." + m.group(1).replace(" ", "_")
            return [self.add(text, kind="semantic", key=key, importance=0.8, **kw)]
        m = re.match(r"(?i)i (?:prefer|like|love) (.+)", low)
        if m:
            return [self.add(text, kind="semantic", key="user.preference",
                             importance=0.7, **kw)]
        return [self.add(text, kind="episodic", **kw)]

    # -- read --------------------------------------------------------------
    def _visible(self, item: MemoryItem, at_time: Optional[float]) -> bool:
        if at_time is None:
            return item.active
        return item.valid_from <= at_time and (
            item.valid_to is None or at_time < item.valid_to)

    def search(self, query: str, k: int = 5, *, kind: Optional[str] = None,
               at_time: Optional[float] = None,
               now: Optional[float] = None) -> list[tuple[MemoryItem, float]]:
        now = time.time() if now is None else now
        pool = [i for i in self._items.values()
                if self._visible(i, at_time) and (kind is None or i.kind == kind)]
        if not pool:
            return []
        docs = {i.id: Counter(tokenize(i.content + " " + " ".join(i.tags)))
                for i in pool}
        df: Counter = Counter()
        for counts in docs.values():
            df.update(counts.keys())
        n = len(pool)

        def vec(counts: Counter) -> dict[str, float]:
            return {t: (1 + math.log(c)) * (math.log((n + 1) / (df[t] + 1)) + 1)
                    for t, c in counts.items()}

        qv = vec(Counter(tokenize(query)))
        qnorm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
        scored = []
        for item in pool:
            dv = vec(docs[item.id])
            dnorm = math.sqrt(sum(v * v for v in dv.values())) or 1.0
            cos = sum(qv[t] * dv.get(t, 0.0) for t in qv) / (qnorm * dnorm)
            if cos <= 0:
                continue
            age_days = max(0.0, (now - item.created_at) / 86400.0)
            recency = math.exp(-age_days / 90.0)          # ~90-day half-life-ish
            score = cos * (0.6 + 0.4 * item.importance) * (0.7 + 0.3 * recency)
            if item.kind == "core":
                score *= 1.25
            scored.append((item, round(score, 6)))
        scored.sort(key=lambda p: p[1], reverse=True)
        for item, _ in scored[:k]:
            item.access_count += 1
        return scored[:k]

    def recall_context(self, query: str, k: int = 5, **kw) -> str:
        """Render retrieved memories as a prompt-ready block."""
        hits = self.search(query, k=k, **kw)
        if not hits:
            return "(no relevant memory)"
        return "\n".join(f"- [{i.kind}] {i.content}" for i, _ in hits)

    def core_block(self) -> str:
        """Always-in-context core memory (Letta-style)."""
        core = [i for i in self._items.values() if i.kind == "core" and i.active]
        return "\n".join(f"- {i.content}" for i in core) or "(empty core memory)"

    def neighbours(self, item_id: str) -> list[MemoryItem]:
        return [self._items[i] for i in self._edges.get(item_id, ())
                if i in self._items]

    def get_by_key(self, key: str) -> Optional[MemoryItem]:
        for item in self._items.values():
            if item.key == key and item.active:
                return item
        return None

    # -- maintenance -------------------------------------------------------
    def consolidate(self, min_episodes: int = 3) -> Optional[MemoryItem]:
        """Fold frequently-accessed episodes into one semantic summary."""
        hot = [i for i in self._items.values()
               if i.kind == "episodic" and i.active and i.access_count >= 2]
        if len(hot) < min_episodes:
            return None
        summary = "Consolidated: " + "; ".join(i.content for i in hot)
        return self.add(summary, kind="semantic", importance=0.75,
                        tags=["consolidated"], source="consolidation")

    def forget(self, item_id: str) -> bool:
        item = self._items.pop(item_id, None)
        if item is None:
            return False
        for nbr in self._edges.pop(item_id, ()):
            self._edges[nbr].discard(item_id)
        return True

    def stats(self) -> dict:
        by_kind = Counter(i.kind for i in self._items.values() if i.active)
        return {"total": len(self._items),
                "active": sum(1 for i in self._items.values() if i.active),
                "superseded": sum(1 for i in self._items.values()
                                  if i.superseded_by),
                "by_kind": dict(by_kind),
                "graph_edges": sum(len(v) for v in self._edges.values()) // 2}

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> None:
        data = {"items": [asdict(i) for i in self._items.values()]}
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2),
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "MemoryStore":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls()
        for raw in data["items"]:
            item = MemoryItem(**raw)
            store._items[item.id] = item
        for a in store._items.values():
            for b in store._items.values():
                if a.id < b.id and set(a.entities) & set(b.entities):
                    store._edges[a.id].add(b.id)
                    store._edges[b.id].add(a.id)
        return store
