import logging
import time
import uuid
from collections.abc import Callable, Iterable

import chromadb

from .dataclasses import Decision, Memory, MemoryChange, Message, SearchResults
from .kobold import KoboldInterface

log = logging.getLogger(__name__)

DEFAULT_WINDOW_SIZE = 40
# How many of a user's most similar stored facts a new fact is reconciled against
DEFAULT_RECONCILE_CANDIDATES = 5


class Grammory:
    def __init__(
        self,
        collection: chromadb.Collection,
        kobold_client: KoboldInterface,
        window_size: int = DEFAULT_WINDOW_SIZE,
        reconcile_candidates: int = DEFAULT_RECONCILE_CANDIDATES,
        now: Callable[[], float] = time.time,
    ):
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        if reconcile_candidates < 1:
            raise ValueError("reconcile_candidates must be at least 1")
        self.collection = collection
        self.kobold_client = kobold_client
        self.window_size = window_size
        self.reconcile_candidates = reconcile_candidates
        self.now = now

    def add_user_fact(
        self, messages: list[Message], user_ids: list[str] | None = None, source: str = ""
    ) -> list[MemoryChange]:
        """Learn facts about the people in a conversation and fold them into what's stored.

        messages is the conversation in order, with every speaker in it: the other messages give
        each person's words their meaning. It's read in windows of window_size messages, with one
        kobold call per target user who speaks in a window.

        user_ids are the people to learn about, by default everyone who speaks. Pass only the
        people to skip an assistant or bot that takes part in the conversation.

        Each fact is then reconciled, in order, against the user's most similar stored facts: it's
        added, it updates or deletes one of them, or it's dropped as already known. source (e.g.
        "discord") is kept on the facts added or updated.

        Returns what happened to each extracted fact. Raises KoboldError if kobold fails. A failure
        during extraction stores nothing; one during reconciling keeps the changes made before it.
        Either way the batch can be retried: facts already stored come back as NOOP.
        """
        if user_ids is None:
            user_ids = [message.user_id for message in messages]
        targets = list(dict.fromkeys(user_ids))

        extracted: list[tuple[str, str]] = []
        for start in range(0, len(messages), self.window_size):
            window = messages[start : start + self.window_size]
            speakers = {message.user_id for message in window}
            for user_id in targets:
                if user_id in speakers:
                    facts = self.kobold_client.extract_facts(window, user_id)
                    extracted.extend((user_id, fact) for fact in facts)

        return [self._reconcile(user_id, fact, source) for user_id, fact in extracted]

    def _reconcile(self, user_id: str, fact: str, source: str) -> MemoryChange:
        similar = self._similar(user_id, fact)
        decision = _exact_duplicate(fact, similar)
        if decision is None:
            if similar:
                decision = self.kobold_client.reconcile(fact, [m.memory for m in similar])
            else:
                decision = Decision("ADD")

        change = self._apply(user_id, fact, source, decision, similar)
        log.info(
            "reconcile user=%s fact=%r -> %s memory=%s old=%r new=%r",
            user_id, fact, change.action, change.memory_id, change.old, change.new,
        )
        return change

    def _similar(self, user_id: str, fact: str) -> list[Memory]:
        result = self.collection.query(
            query_texts=[fact], where={"user_id": user_id}, n_results=self.reconcile_candidates
        )
        return [
            _memory(id, document, metadata, distance)
            for id, document, metadata, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    def _apply(
        self, user_id: str, fact: str, source: str, decision: Decision, similar: list[Memory]
    ) -> MemoryChange:
        if decision.action == "ADD":
            memory_id = self._insert(user_id, fact, source)
            return MemoryChange(user_id, "ADD", fact, memory_id=memory_id, new=fact)

        target = similar[decision.index]
        if decision.action == "UPDATE":
            self._rewrite(target.id, decision.text, source)
            return MemoryChange(
                user_id, "UPDATE", fact, memory_id=target.id, old=target.memory, new=decision.text
            )
        if decision.action == "DELETE":
            self.collection.delete(ids=[target.id])
            return MemoryChange(user_id, "DELETE", fact, memory_id=target.id, old=target.memory)
        return MemoryChange(user_id, "NOOP", fact, memory_id=target.id)

    def _insert(self, user_id: str, text: str, source: str) -> str:
        now = int(self.now())
        memory_id = str(uuid.uuid7())
        self.collection.add(
            ids=[memory_id],
            documents=[text],
            metadatas=[{
                "user_id": user_id,
                "created_at": now,
                "updated_at": now,
                # a new fact counts as just recalled, so it isn't pruned as stale straight away
                "last_recalled_at": now,
                "source": source,
            }],
        )
        return memory_id

    def _rewrite(self, memory_id: str, text: str, source: str | None) -> None:
        metadata: dict = {"updated_at": int(self.now())}
        if source:
            metadata["source"] = source
        self.collection.update(ids=[memory_id], documents=[text], metadatas=[metadata])

    def search(self, query: str, filters: dict | None = None, n_results: int = 3) -> SearchResults:
        result = self.collection.query(query_texts=[query], where=filters, n_results=n_results)
        return SearchResults(results=[
            _memory(id, document, metadata, distance)
            for id, document, metadata, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ])

    def get_all(self, user_id: str) -> list[Memory]:
        """Every fact stored about a user, oldest first."""
        result = self.collection.get(where={"user_id": user_id})
        memories = [
            _memory(id, document, metadata)
            for id, document, metadata in zip(result["ids"], result["documents"], result["metadatas"])
        ]
        return sorted(memories, key=lambda m: (m.created_at, m.id))

    def update(self, memory_id: str, text: str) -> None:
        """Reword a stored fact. Raises KeyError if there's no such fact."""
        self._require(memory_id)
        self._rewrite(memory_id, text, None)

    def delete(self, memory_id: str) -> None:
        """Forget one fact. Raises KeyError if there's no such fact."""
        self._require(memory_id)
        self.collection.delete(ids=[memory_id])

    def delete_all(self, user_id: str) -> int:
        """Forget everything about a user. Returns how many facts were deleted."""
        ids = self.collection.get(where={"user_id": user_id}, include=[])["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def prune(self, user_id: str, max_facts: int) -> int:
        """Keep at most max_facts facts about a user, dropping the least recently recalled first
        (the oldest first among equals). Returns how many were deleted."""
        if max_facts < 0:
            raise ValueError("max_facts can't be negative")
        memories = self.get_all(user_id)
        if len(memories) <= max_facts:
            return 0
        keep_last = sorted(memories, key=lambda m: (m.last_recalled_at, m.created_at, m.id))
        drop = [m.id for m in keep_last[: len(memories) - max_facts]]
        self.collection.delete(ids=drop)
        return len(drop)

    def delete_idle(self, before: int) -> int:
        """Forget every fact, whoever it's about, last recalled before this epoch time. A new fact
        counts as recalled when it's added. Returns how many were deleted."""
        ids = self.collection.get(where={"last_recalled_at": {"$lt": before}}, include=[])["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def mark_recalled(self, memory_ids: Iterable[str]) -> None:
        """Record that facts were used, e.g. put in a prompt. Unknown IDs are ignored."""
        ids = list(dict.fromkeys(memory_ids))
        if not ids:
            return
        now = int(self.now())
        found = self.collection.get(ids=ids, include=[])["ids"]
        if found:
            self.collection.update(ids=found, metadatas=[{"last_recalled_at": now} for _ in found])

    def _require(self, memory_id: str) -> None:
        if not self.collection.get(ids=[memory_id], include=[])["ids"]:
            raise KeyError(memory_id)


def _exact_duplicate(fact: str, similar: list[Memory]) -> Decision | None:
    """A NOOP without asking kobold when the fact is already stored word for word."""
    wanted = _normalize(fact)
    for index, memory in enumerate(similar):
        if _normalize(memory.memory) == wanted:
            return Decision("NOOP", index)
    return None


def _normalize(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(".")


def _as_int(value) -> int:
    # facts stored before the metadata were epoch ints have a str timestamp: treat them as old
    return value if isinstance(value, int) else 0


def _memory(id: str, document: str, metadata: dict, distance: float | None = None) -> Memory:
    return Memory(
        id=id,
        user_id=metadata.get("user_id", ""),
        memory=document,
        created_at=_as_int(metadata.get("created_at")),
        updated_at=_as_int(metadata.get("updated_at")),
        last_recalled_at=_as_int(metadata.get("last_recalled_at")),
        source=metadata.get("source", ""),
        distance=distance,
    )
