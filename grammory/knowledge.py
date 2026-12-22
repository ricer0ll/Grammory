import logging
import time
import uuid
from collections.abc import Callable

import chromadb

from .client import DEFAULT_RECONCILE_CANDIDATES
from .dataclasses import Decision, Episode, KnowledgeChange, KnowledgeFact, Message, Statement
from .prompts import format_date
from .kobold import KoboldInterface
from .store import FactStore, as_int, find_exact, importance_of, new_times
from .windows import DEFAULT_WINDOW_SIZE, windows

log = logging.getLogger(__name__)

# Messages summed up into episodes at a time: more than for facts, since only the gist is kept
EPISODE_WINDOW_SIZE = 100


class KnowledgeBase(FactStore):
    """Facts a group shares that aren't about one person: places, plans, rules, names for things.
    There's one base for everyone. Give it its own collection, apart from Grammory's."""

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

    def add(self, messages: list[Message], user_ids: list[str], source: str = "") -> list[KnowledgeChange]:
        """Learn general facts from a conversation and fold them into what's stored.

        messages is the conversation in order, with every speaker in it. It's read in windows of
        window_size messages, which overlap a little, with one kobold call per window. user_ids are
        the people whose word counts: leave out an assistant or bot, whose messages are then only
        context.

        Each fact is reconciled, in order, against the most similar stored facts, whoever stated
        them, the same way Grammory.add_user_fact does. source is kept on the facts added or
        updated.

        Returns what happened to each extracted fact. Raises KoboldError if kobold fails; the batch
        can then be retried, as with add_user_fact.
        """
        statements: list[Statement] = []
        for window, speakers in windows(messages, self.window_size):
            targets = [user_id for user_id in dict.fromkeys(user_ids) if user_id in speakers]
            if targets:
                statements.extend(self.kobold_client.extract_knowledge(window, targets))
        return [self._reconcile(statement, source) for statement in statements]

    def add_episodes(self, messages: list[Message], user_ids: list[str], source: str = "") -> list[KnowledgeFact]:
        """Write down what happened in a conversation, if it's worth remembering, dated by when the
        conversation started. user_ids are the people in it, as for add.

        Episodes are kept, searched, pruned and deleted with the facts, but never reconciled: adding
        the same conversation twice tells it twice. Returns the ones added. Raises KoboldError if
        kobold fails, and then adds none.
        """
        found: list[tuple[Episode, str]] = []
        for window, speakers in windows(messages, EPISODE_WINDOW_SIZE):
            targets = [user_id for user_id in dict.fromkeys(user_ids) if user_id in speakers]
            if targets:
                day = next((format_date(m.sent_at.date()) for m in window if m.sent_at), None)
                for episode in self.kobold_client.extract_episodes(window, targets):
                    found.append((episode, f"On {day}: {episode.text}" if day else episode.text))

        added = []
        for episode, text in found:
            metadata = {
                "kind": "episode", "source": source, "stated_by": _join(episode.people),
                "importance": episode.importance, **new_times(self.now()),
            }
            fact_id = str(uuid.uuid7())
            self.collection.add(ids=[fact_id], documents=[text], metadatas=[metadata])
            log.info("episode %r people=%s id=%s", text, episode.people, fact_id)
            added.append(_knowledge(fact_id, text, metadata))
        return added

    def _reconcile(self, statement: Statement, source: str) -> KnowledgeChange:
        fact = statement.fact
        # what happened stays as it was, whatever is learned later
        similar = self._search(fact, self.reconcile_candidates, {"kind": {"$ne": "episode"}})
        stored = [k.fact for k in similar]
        duplicate = find_exact(fact, stored)
        if duplicate is not None:
            decision = Decision("NOOP", duplicate)
        elif similar:
            decision = self.kobold_client.reconcile_knowledge(fact, stored)
        else:
            decision = Decision("ADD")

        change = self._apply(statement, source, decision, similar)
        log.info(
            "reconcile knowledge fact=%r stated_by=%s -> %s id=%s old=%r new=%r",
            fact, statement.stated_by, change.action, change.knowledge_id, change.old, change.new,
        )
        return change

    def _apply(
        self, statement: Statement, source: str, decision: Decision, similar: list[KnowledgeFact]
    ) -> KnowledgeChange:
        change = KnowledgeChange(decision.action, statement.fact, statement.stated_by)
        if decision.action == "ADD":
            change.knowledge_id = str(uuid.uuid7())
            change.new = statement.fact
            self.collection.add(
                ids=[change.knowledge_id],
                documents=[statement.fact],
                metadatas=[{
                    "source": source, "stated_by": _join([statement.stated_by]),
                    "importance": statement.importance, **new_times(self.now()),
                }],
            )
            return change

        target = similar[decision.index]
        change.knowledge_id = target.id
        importance = max(target.importance, statement.importance)
        if decision.action == "UPDATE":
            change.old, change.new = target.fact, decision.text
            # it now reads the way this person put it, so it's theirs alone
            now = int(self.now())
            metadata = {
                "updated_at": now, "last_recalled_at": now, "importance": importance,
                "stated_by": _join([statement.stated_by]),
            }
            if source:
                metadata["source"] = source
            self.collection.update(ids=[target.id], documents=[decision.text], metadatas=[metadata])
        elif decision.action == "DELETE":
            change.old = target.fact
            self.collection.delete(ids=[target.id])
        else:
            # hearing it again keeps it in mind, as recalling it does
            self.mark_recalled([target.id])
            if importance != target.importance:
                self.collection.update(ids=[target.id], metadatas=[{"importance": importance}])
            if statement.stated_by not in target.stated_by:
                self._set_stated_by(target.id, [*target.stated_by, statement.stated_by])
        return change

    def search(self, query: str, n_results: int = 3) -> list[KnowledgeFact]:
        """The facts and episodes closest to query, closest first."""
        return self._search(query, n_results, None)

    def _search(self, query: str, n_results: int, where: dict | None) -> list[KnowledgeFact]:
        result = self.collection.query(query_texts=[query], where=where, n_results=n_results)
        return [
            _knowledge(id, document, metadata, distance)
            for id, document, metadata, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    def get_all(self) -> list[KnowledgeFact]:
        """Every fact, oldest first."""
        result = self.collection.get()
        facts = [
            _knowledge(id, document, metadata)
            for id, document, metadata in zip(result["ids"], result["documents"], result["metadatas"])
        ]
        return sorted(facts, key=lambda k: (k.created_at, k.id))

    def forget_speaker(self, user_id: str) -> int:
        """Forget every fact only this person stated and every episode they're in, and that they
        stated the other facts. Returns how many were deleted."""
        only_theirs = []
        for fact in self.get_all():
            if fact.stated_by == [user_id] or (fact.kind == "episode" and user_id in fact.stated_by):
                only_theirs.append(fact.id)
            elif user_id in fact.stated_by:
                self._set_stated_by(fact.id, [other for other in fact.stated_by if other != user_id])
        if only_theirs:
            self.collection.delete(ids=only_theirs)
        return len(only_theirs)

    def prune(self, max_facts: int) -> int:
        """Keep at most max_facts facts, dropping the least recently recalled first (trivia sooner,
        what matters a lot later, the oldest first among equals). Returns how many were deleted."""
        return self._drop_least_recalled(self.get_all(), max_facts)

    def _set_stated_by(self, fact_id: str, user_ids: list[str]) -> None:
        self.collection.update(ids=[fact_id], metadatas=[{"stated_by": _join(user_ids)}])


# Chroma metadata values are plain scalars here, so the user_ids are kept as one string
def _join(user_ids: list[str]) -> str:
    return "\n".join(user_ids)


def _knowledge(id: str, document: str, metadata: dict, distance: float | None = None) -> KnowledgeFact:
    return KnowledgeFact(
        id=id,
        fact=document,
        created_at=as_int(metadata.get("created_at")),
        updated_at=as_int(metadata.get("updated_at")),
        last_recalled_at=as_int(metadata.get("last_recalled_at")),
        source=metadata.get("source", ""),
        importance=importance_of(metadata),
        kind=metadata.get("kind", "fact"),
        stated_by=[user_id for user_id in metadata.get("stated_by", "").split("\n") if user_id],
        distance=distance,
    )
