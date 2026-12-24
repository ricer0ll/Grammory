import logging
import time
import uuid
from collections.abc import Callable

import chromadb

from .client import DEFAULT_RECONCILE_CANDIDATES
from .dataclasses import Decision, Message, Opinion, OpinionChange, View
from .kobold import KoboldInterface
from .store import FactStore, as_int, find_exact, importance_of, new_times, replaced
from .windows import DEFAULT_WINDOW_SIZE, windows

log = logging.getLogger(__name__)

# Opinions of the people in a conversation the bot goes over again
KNOWN_PER_PERSON = 3
MAX_KNOWN = 12
# Opinions this weak are mostly about small talk, and aren't kept
PASSING_THOUGHT = 1


class OpinionBase(FactStore):
    """What a bot thinks: of people, of what they say, and its own tastes. Give it its own collection.
    Opinions are never compared with facts, so what the bot thinks can't change what people said."""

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

    def form(
        self,
        messages: list[Message],
        user_ids: list[str],
        name: str,
        persona: str,
        feelings: dict[str, str] | None = None,
        source: str = "",
    ) -> list[OpinionChange]:
        """Have the bot make up its mind about what was said in a conversation, and fold that into what
        it thought already.

        messages is the conversation in order, with every speaker in it, and user_ids the people it can
        have an opinion of. name is what the bot goes by in it, persona who it is, and feelings how it
        feels about people, by user_id. For each window of window_size messages, one kobold call to see
        if it shows an opinion of someone there to be wrong, if there are any, and one to form new ones;
        then up to 2 for each new one that's close to a stored one.

        Returns what happened to each opinion. Raises KoboldError if kobold fails; the batch can then be
        retried, since an opinion it already has isn't stored again.
        """
        views: list[View] = []
        changes: list[OpinionChange] = []
        rethought: set[str] = set()
        for window, speakers in windows(messages, self.window_size):
            targets = [user_id for user_id in dict.fromkeys(user_ids) if user_id in speakers]
            if not targets:
                continue
            known = self._known(targets)
            if known:
                decision = self.kobold_client.rethink(window, [o.opinion for o in known], name)
                if decision.action == "UPDATE":
                    target = known[decision.index]
                    rethought.add(target.id)
                    changes.append(self._apply(View(decision.text, target.importance, target.about), source, decision, target))
            views.extend(self.kobold_client.form_opinions(window, targets, name, persona, feelings or {}))
        kept = [view for view in views if view.importance > PASSING_THOUGHT]
        return changes + [self._reconcile(view, source, rethought) for view in kept]

    def _known(self, user_ids: list[str]) -> list[Opinion]:
        known = []
        for user_id in user_ids:
            theirs = sorted(self.get_all(user_id), key=lambda o: (-o.importance, -o.updated_at))
            known.extend(theirs[:KNOWN_PER_PERSON])
        return known[:MAX_KNOWN]

    def _reconcile(self, view: View, source: str, rethought: set[str]) -> OpinionChange:
        about = view.about or ""
        # what it thinks of one person says nothing about what it thinks of another
        similar = self.search(view.text, self.reconcile_candidates, about)
        stored = [o.opinion for o in similar]
        duplicate = find_exact(view.text, stored)
        if duplicate is not None:
            decision = Decision("NOOP", duplicate)
        elif similar:
            decision = self.kobold_client.reconcile_opinion(view.text, stored)
        else:
            decision = Decision("ADD")
        target = None if decision.action == "ADD" else similar[decision.index]
        if target and target.id in rethought:  # the same conversation just changed its mind on this
            decision = Decision("NOOP", decision.index)
        return self._apply(view, source, decision, target)

    def _apply(self, view: View, source: str, decision: Decision, target: Opinion | None) -> OpinionChange:
        about = view.about or ""
        change = OpinionChange(decision.action, view.text, about)
        if target is None:
            change.opinion_id, change.new = str(uuid.uuid7()), view.text
            self.collection.add(
                ids=[change.opinion_id],
                documents=[view.text],
                metadatas=[{"about": about, "source": source, "importance": view.importance, **new_times(self.now())}],
            )
        else:
            change.opinion_id = target.id
            now = int(self.now())
            metadata = {"last_recalled_at": now, "importance": max(target.importance, view.importance)}
            if decision.action == "UPDATE":
                change.old, change.new = target.opinion, decision.text
                metadata["updated_at"] = metadata["last_heard_at"] = now
                metadata.update(replaced(target.opinion, decision.text, now))
                if source:
                    metadata["source"] = source
                self.collection.update(ids=[target.id], documents=[decision.text], metadatas=[metadata])
            else:
                self.collection.update(ids=[target.id], metadatas=[metadata])
                self._heard_again(target.id)
        log.info(
            "opinion %r about=%s -> %s id=%s old=%r new=%r",
            view.text, about, change.action, change.opinion_id, change.old, change.new,
        )
        return change

    def search(self, query: str, n_results: int = 3, about: str | None = None) -> list[Opinion]:
        """The opinions closest to query, closest first: of the person with user_id about, of anything
        that isn't a person if it's empty, or all of them if it's None."""
        where = None if about is None else {"about": about}
        result = self.collection.query(query_texts=[query], where=where, n_results=n_results)
        return [
            _opinion(id, document, metadata, distance)
            for id, document, metadata, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    def get_all(self, about: str | None = None) -> list[Opinion]:
        """Every opinion, oldest first. about is as for search."""
        result = self.collection.get(where=None if about is None else {"about": about})
        opinions = [
            _opinion(id, document, metadata)
            for id, document, metadata in zip(result["ids"], result["documents"], result["metadatas"])
        ]
        return sorted(opinions, key=lambda o: (o.created_at, o.id))

    def forget_person(self, user_id: str) -> int:
        """Forget every opinion of a person. Returns how many were deleted."""
        if not user_id:
            raise ValueError("user_id can't be empty")
        ids = self.collection.get(where={"about": user_id}, include=[])["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def prune(self, max_opinions: int) -> int:
        """Keep at most max_opinions opinions, dropping the least recently recalled first (trivia sooner,
        what matters a lot later, the oldest first among equals). Returns how many were deleted."""
        return self._drop_least_recalled(self.get_all(), max_opinions)


def _opinion(id: str, document: str, metadata: dict, distance: float | None = None) -> Opinion:
    return Opinion(
        id=id,
        opinion=document,
        created_at=as_int(metadata.get("created_at")),
        updated_at=as_int(metadata.get("updated_at")),
        last_recalled_at=as_int(metadata.get("last_recalled_at")),
        source=metadata.get("source", ""),
        importance=importance_of(metadata),
        about=metadata.get("about", ""),
        distance=distance,
        repeats=as_int(metadata.get("repeats")),
        previous=metadata.get("previous", ""),
        previous_until=as_int(metadata.get("previous_until")),
    )
