import logging
import time
import uuid
from collections.abc import Callable

import chromadb

from .dataclasses import DEFAULT_IMPORTANCE, Decision, Fact, Memory, MemoryChange, Message, SearchResults
from .kobold import KoboldInterface
from .store import FactStore, as_int, find_exact, importance_of, new_times
from .windows import DEFAULT_WINDOW_SIZE, windows

log = logging.getLogger(__name__)

# How many of a user's most similar stored facts a new fact is reconciled against
DEFAULT_RECONCILE_CANDIDATES = 5
# What an impression is drawn from, at most
IMPRESSION_FACTS = 30
IMPRESSION_MESSAGES = 60

_NOT_IMPRESSION = {"kind": {"$ne": "impression"}}


class Grammory(FactStore):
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
        super().__init__(collection, now)
        self.kobold_client = kobold_client
        self.window_size = window_size
        self.reconcile_candidates = reconcile_candidates

    def add_user_fact(
        self, messages: list[Message], user_ids: list[str] | None = None, source: str = ""
    ) -> list[MemoryChange]:
        """Learn facts about the people in a conversation and fold them into what's stored.

        messages is the conversation in order, with every speaker in it: the other messages give
        each person's words their meaning. It's read in windows of window_size messages, which
        overlap a little, with one kobold call per target user who says something new in a window.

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

        extracted: list[tuple[str, Fact]] = []
        for window, speakers in windows(messages, self.window_size):
            for user_id in targets:
                if user_id in speakers:
                    facts = self.kobold_client.extract_facts(window, user_id)
                    extracted.extend((user_id, fact) for fact in facts)

        return [self._reconcile(user_id, fact, source) for user_id, fact in extracted]

    def _reconcile(self, user_id: str, learned: Fact, source: str) -> MemoryChange:
        fact = learned.text
        similar = self._similar(user_id, fact)
        decision = _exact_duplicate(fact, similar)
        if decision is None:
            if similar:
                decision = self.kobold_client.reconcile(fact, [m.memory for m in similar])
            else:
                decision = Decision("ADD")

        change = self._apply(user_id, learned, source, decision, similar)
        log.info(
            "reconcile user=%s fact=%r -> %s memory=%s old=%r new=%r",
            user_id, fact, change.action, change.memory_id, change.old, change.new,
        )
        return change

    def _similar(self, user_id: str, fact: str) -> list[Memory]:
        result = self.collection.query(
            query_texts=[fact], where={"$and": [{"user_id": user_id}, _NOT_IMPRESSION]}, n_results=self.reconcile_candidates
        )
        return [
            _memory(id, document, metadata, distance)
            for id, document, metadata, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    def _apply(
        self, user_id: str, learned: Fact, source: str, decision: Decision, similar: list[Memory]
    ) -> MemoryChange:
        fact = learned.text
        if decision.action == "ADD":
            memory_id = self._insert(user_id, fact, source, learned.importance)
            return MemoryChange(user_id, "ADD", fact, memory_id=memory_id, new=fact)

        target = similar[decision.index]
        importance = max(target.importance, learned.importance)
        if decision.action == "UPDATE":
            self._rewrite(target.id, decision.text, source, importance)
            return MemoryChange(
                user_id, "UPDATE", fact, memory_id=target.id, old=target.memory, new=decision.text
            )
        if decision.action == "DELETE":
            self.collection.delete(ids=[target.id])
            return MemoryChange(user_id, "DELETE", fact, memory_id=target.id, old=target.memory)
        # hearing it again keeps it in mind, as recalling it does
        self.mark_recalled([target.id])
        if importance != target.importance:
            self.collection.update(ids=[target.id], metadatas=[{"importance": importance}])
        return MemoryChange(user_id, "NOOP", fact, memory_id=target.id)

    def _insert(self, user_id: str, text: str, source: str, importance: int = DEFAULT_IMPORTANCE) -> str:
        memory_id = str(uuid.uuid7())
        self.collection.add(
            ids=[memory_id],
            documents=[text],
            metadatas=[{"user_id": user_id, "source": source, "importance": importance, **new_times(self.now())}],
        )
        return memory_id

    def _rewrite(self, memory_id: str, text: str, source: str | None, importance: int | None = None) -> None:
        now = int(self.now())
        metadata: dict = {"updated_at": now, "last_recalled_at": now}
        if source:
            metadata["source"] = source
        if importance:
            metadata["importance"] = importance
        self.collection.update(ids=[memory_id], documents=[text], metadatas=[metadata])

    def search(self, query: str, filters: dict | None = None, n_results: int = 3) -> SearchResults:
        where = {"$and": [filters, _NOT_IMPRESSION]} if filters else _NOT_IMPRESSION
        result = self.collection.query(query_texts=[query], where=where, n_results=n_results)
        return SearchResults(results=[
            _memory(id, document, metadata, distance)
            for id, document, metadata, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ])

    def get_all(self, user_id: str) -> list[Memory]:
        """Every fact stored about a user, oldest first. Their impression isn't one."""
        result = self.collection.get(where={"$and": [{"user_id": user_id}, _NOT_IMPRESSION]})
        memories = [
            _memory(id, document, metadata)
            for id, document, metadata in zip(result["ids"], result["documents"], result["metadatas"])
        ]
        return sorted(memories, key=lambda m: (m.created_at, m.id))

    def update_impression(self, messages: list[Message], user_id: str) -> Memory | None:
        """Describe who a user is overall, in 2-3 sentences, from their stored facts, their previous
        impression and what they said lately. messages are only theirs, in order. One kobold call.

        There's one impression per user, apart from their facts: search, get_all and prune leave it
        out, while delete, delete_idle, delete_all and mark_recalled cover it. Returns None, and keeps
        the previous one, if there's nothing to go on or the model gave no whole sentence.
        """
        if not messages:
            return None
        facts = sorted(self.get_all(user_id), key=lambda m: (-m.importance, -m.updated_at))[:IMPRESSION_FACTS]
        previous = self.impression(user_id)
        text = self.kobold_client.describe(
            messages[-IMPRESSION_MESSAGES:], [m.memory for m in facts], previous.memory if previous else None
        )
        if not text:
            log.warning("no impression of user=%s", user_id)
            return previous
        metadata = {"user_id": user_id, "kind": "impression", "source": "", "importance": 3, **new_times(self.now())}
        if previous:
            metadata["created_at"] = previous.created_at
        self.collection.upsert(ids=[_impression_id(user_id)], documents=[text], metadatas=[metadata])
        log.info("impression user=%s old=%r new=%r", user_id, previous and previous.memory, text)
        return self.impression(user_id)

    def impression(self, user_id: str) -> Memory | None:
        """Who a user is overall, if update_impression has described them."""
        result = self.collection.get(ids=[_impression_id(user_id)])
        if not result["ids"]:
            return None
        return _memory(result["ids"][0], result["documents"][0], result["metadatas"][0])

    def drop_impression(self, user_id: str) -> None:
        """Forget a user's impression, e.g. because it may repeat a fact they had deleted."""
        self.collection.delete(ids=[_impression_id(user_id)])

    def update(self, memory_id: str, text: str) -> None:
        """Reword a stored fact. Raises KeyError if there's no such fact."""
        self._require(memory_id)
        self._rewrite(memory_id, text, None)

    def delete_all(self, user_id: str) -> int:
        """Forget everything about a user. Returns how many facts were deleted, their impression
        included."""
        ids = self.collection.get(where={"user_id": user_id}, include=[])["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def prune(self, user_id: str, max_facts: int) -> int:
        """Keep at most max_facts facts about a user, dropping the least recently recalled first
        (trivia sooner, what matters a lot later, the oldest first among equals). Returns how many were deleted."""
        return self._drop_least_recalled(self.get_all(user_id), max_facts)


def _impression_id(user_id: str) -> str:
    return f"impression-{user_id}"


def _exact_duplicate(fact: str, similar: list[Memory]) -> Decision | None:
    """A NOOP without asking kobold when the fact is already stored word for word."""
    index = find_exact(fact, [m.memory for m in similar])
    return None if index is None else Decision("NOOP", index)


def _memory(id: str, document: str, metadata: dict, distance: float | None = None) -> Memory:
    return Memory(
        id=id,
        user_id=metadata.get("user_id", ""),
        memory=document,
        created_at=as_int(metadata.get("created_at")),
        updated_at=as_int(metadata.get("updated_at")),
        last_recalled_at=as_int(metadata.get("last_recalled_at")),
        source=metadata.get("source", ""),
        importance=importance_of(metadata),
        distance=distance,
    )
