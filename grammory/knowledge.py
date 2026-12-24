import logging
import time
import uuid
from collections.abc import Callable
from datetime import date

import chromadb

from .client import DEFAULT_RECONCILE_CANDIDATES, Grammory
from .dataclasses import Decision, Episode, Fact, KnowledgeChange, KnowledgeFact, Message, Statement
from .dates import format_date, starting_date
from .kobold import KoboldInterface
from .store import FactStore, as_int, find_exact, importance_of, join_ids, new_times, replaced, split_ids
from .windows import DEFAULT_WINDOW_SIZE, windows

log = logging.getLogger(__name__)

# Messages summed up into episodes at a time: more than for facts, since only the gist is kept
EPISODE_WINDOW_SIZE = 100

# What new facts are compared with: only other facts
_FACTS = {"kind": {"$nin": ["episode", "web"]}}


class KnowledgeBase(FactStore):
    """Facts a group shares that aren't about one person: places, plans, rules, names for things.
    There's one base for everyone. Give it its own collection, apart from Grammory's.

    memories is where facts people state about somebody else go, as hearsay. Without it they're
    dropped."""

    def __init__(
        self,
        collection: chromadb.Collection,
        kobold_client: KoboldInterface,
        window_size: int = DEFAULT_WINDOW_SIZE,
        reconcile_candidates: int = DEFAULT_RECONCILE_CANDIDATES,
        now: Callable[[], float] = time.time,
        memories: Grammory | None = None,
    ):
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        if reconcile_candidates < 1:
            raise ValueError("reconcile_candidates must be at least 1")
        super().__init__(collection, now)
        self.kobold_client = kobold_client
        self.window_size = window_size
        self.reconcile_candidates = reconcile_candidates
        self.memories = memories

    def add(
        self,
        messages: list[Message],
        user_ids: list[str],
        source: str = "",
        people: dict[str, str] | None = None,
    ) -> list[KnowledgeChange]:
        """Learn general facts from a conversation and fold them into what's stored.

        messages is the conversation in order, with every speaker in it. It's read in windows of
        window_size messages, which overlap a little, with one kobold call per window. user_ids are
        the people whose word counts: leave out an assistant or bot, whose messages are then only
        context.

        Each fact is reconciled, in order, against the most similar stored facts, whoever stated
        them, the same way Grammory.add_user_fact does. source is kept on the facts added or
        updated.

        What someone states about somebody else is kept with that person's memories, as hearsay (see
        Grammory.add_hearsay). That can be the other people in user_ids and anyone in people, which
        maps the names used for them in the conversation to user_ids.

        Returns what happened to each extracted fact. Raises KoboldError if kobold fails; the batch
        can then be retried, as with add_user_fact.
        """
        statements: list[Statement] = []
        for window, speakers in windows(messages, self.window_size):
            targets = [user_id for user_id in dict.fromkeys(user_ids) if user_id in speakers]
            if targets:
                statements.extend(self.kobold_client.extract_knowledge(window, targets, people))

        changes = []
        for statement in statements:
            if statement.about is None:
                changes.append(self._reconcile(statement, source))
            # what people say about themselves is Grammory.add_user_fact's to learn
            elif self.memories and statement.about != statement.stated_by:
                changes.append(self._add_hearsay(self.memories, statement, source))
        return changes

    def _add_hearsay(self, memories: Grammory, statement: Statement, source: str) -> KnowledgeChange:
        fact = Fact(statement.fact, statement.importance)
        change = memories.add_hearsay(statement.about, fact, statement.stated_by, source)
        return KnowledgeChange(
            change.action, statement.fact, statement.stated_by,
            knowledge_id=change.memory_id, old=change.old, new=change.new, about=statement.about,
        )

    def add_web(self, query: str, results: str, searched_on: date, source: str = "") -> KnowledgeFact | None:
        """Note what a web search found out, dated, if that's worth keeping. One kobold call.

        Notes are kept, searched, pruned and deleted with the facts, as trivia, but no fact is ever
        compared with one, so the web can't change what people said. Searching for the same thing
        again replaces the note. Raises KoboldError if kobold fails.
        """
        text = self.kobold_client.sum_up_search(query, results)
        if not text:
            log.info("nothing worth keeping from searching %r", query)
            return None
        key = " ".join(query.lower().split())
        self.collection.delete(where={"$and": [{"kind": "web"}, {"query": key}]})

        fact = f"Looked up on {format_date(searched_on)}: {text}"
        metadata = {"kind": "web", "query": key, "source": source, "stated_by": "", "importance": 1, **new_times(self.now())}
        fact_id = str(uuid.uuid7())
        self.collection.add(ids=[fact_id], documents=[fact], metadatas=[metadata])
        log.info("web note %r id=%s", fact, fact_id)
        return _knowledge(fact_id, fact, metadata)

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
                "kind": "episode", "source": source, "stated_by": join_ids(episode.people),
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
        similar = self._search(fact, self.reconcile_candidates, _FACTS)
        stored = [k.fact for k in similar]
        duplicate = find_exact(fact, stored)
        if duplicate is not None:
            decision = Decision("NOOP", duplicate)
        elif similar:
            decision = self.kobold_client.reconcile_knowledge(fact, stored)
        else:
            decision = Decision("ADD")
        if decision.action == "DELETE":  # that it's over is worth knowing too
            decision = Decision("UPDATE", decision.index, fact)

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
                    "source": source, "stated_by": join_ids([statement.stated_by]),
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
                "updated_at": now, "last_recalled_at": now, "last_heard_at": now, "importance": importance,
                "stated_by": join_ids([statement.stated_by]),
                **replaced(target.fact, decision.text, now, target.stated_by),
            }
            if source:
                metadata["source"] = source
            self.collection.update(ids=[target.id], documents=[decision.text], metadatas=[metadata])
        else:
            self._heard_again(target.id)
            if importance != target.importance:
                self.collection.update(ids=[target.id], metadatas=[{"importance": importance}])
            if statement.stated_by not in target.stated_by:
                self._set_stated_by(target.id, [*target.stated_by, statement.stated_by])
        return change

    def search(self, query: str, n_results: int = 3, episodes: bool = True) -> list[KnowledgeFact]:
        """The facts, web notes and, unless episodes is False, episodes closest to query, closest first."""
        return self._search(query, n_results, None if episodes else {"kind": {"$ne": "episode"}})

    def search_episodes(
        self, query: str, n_results: int = 3, days: tuple[date, date] | None = None
    ) -> list[KnowledgeFact]:
        """The episodes closest to query, closest first: from the first to the last of days, if given."""
        stored = self.collection.get(where={"kind": "episode"}, include=["documents"])
        ids = []
        for id, text in zip(stored["ids"], stored["documents"]):
            if days is not None:
                day = starting_date(text)
                if day is None or not days[0] <= day <= days[1]:
                    continue
            ids.append(id)
        return self._search(query, min(n_results, len(ids)), None, ids) if ids else []

    def _search(
        self, query: str, n_results: int, where: dict | None, ids: list[str] | None = None
    ) -> list[KnowledgeFact]:
        result = self.collection.query(query_texts=[query], ids=ids, where=where, n_results=n_results)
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
        """Forget every fact only this person stated, the hearsay they told and every episode they're
        in, and that they stated the other facts. Returns how many were deleted."""
        only_theirs = []
        for fact in self.get_all():
            if fact.stated_by == [user_id] or (fact.kind == "episode" and user_id in fact.stated_by):
                only_theirs.append(fact.id)
            elif user_id in fact.stated_by:
                self._set_stated_by(fact.id, [other for other in fact.stated_by if other != user_id])
        if only_theirs:
            self.collection.delete(ids=only_theirs)
        self._forget_previous_told_by(user_id)
        hearsay = self.memories.forget_teller(user_id) if self.memories else 0
        return len(only_theirs) + hearsay

    def prune(self, max_facts: int) -> int:
        """Keep at most max_facts facts, dropping the least recently recalled first (trivia sooner,
        what matters a lot later, the oldest first among equals). Returns how many were deleted."""
        return self._drop_least_recalled(self.get_all(), max_facts)

    def _set_stated_by(self, fact_id: str, user_ids: list[str]) -> None:
        self.collection.update(ids=[fact_id], metadatas=[{"stated_by": join_ids(user_ids)}])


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
        stated_by=split_ids(metadata.get("stated_by", "")),
        distance=distance,
        repeats=as_int(metadata.get("repeats")),
        previous=metadata.get("previous", ""),
        previous_until=as_int(metadata.get("previous_until")),
    )
