import time
from collections.abc import Callable, Iterable

import chromadb

from .dataclasses import DEFAULT_IMPORTANCE
from .matching import says_all_of

# How long a fact of each importance lasts unrecalled, next to an ordinary one
_STAYING_POWER = {1: 0.5, 2: 1.0, 3: 2.0}
# How much longer it lasts for each time it was heard again, up to a number of times
_REPEAT_POWER, _MAX_REPEATS = 0.25, 4
# Hearing it again sooner than this doesn't count: it's the same conversation, or a batch being retried
_REPEAT_AFTER = 24 * 60 * 60


class FactStore:
    """What the person memories and the knowledge base do alike with their Chroma collection."""

    def __init__(self, collection: chromadb.Collection, now: Callable[[], float] = time.time):
        self.collection = collection
        self.now = now

    def delete(self, fact_id: str) -> None:
        """Forget one fact. Raises KeyError if there's no such fact."""
        self._require(fact_id)
        self.collection.delete(ids=[fact_id])

    def delete_idle(self, before: int) -> int:
        """Forget every ordinary fact, whoever it's about, last recalled before this epoch time.
        Trivia goes in half that time, and what matters a lot in twice. A new fact counts as recalled
        when it's added. Returns how many were deleted."""
        found = self.collection.get(include=["metadatas"])
        ids = [
            id for id, metadata in zip(found["ids"], found["metadatas"])
            if self._staleness(
                as_int(metadata.get("last_recalled_at")), importance_of(metadata), as_int(metadata.get("repeats"))
            ) > self.now() - before
        ]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def _staleness(self, last_recalled_at: int, importance: int, repeats: int) -> float:
        """How long ago a fact was recalled, counted slower the more it matters and the more often it was
        heard."""
        power = _STAYING_POWER[importance] * (1 + _REPEAT_POWER * min(repeats, _MAX_REPEATS))
        return (self.now() - last_recalled_at) / power

    def _heard_again(self, fact_id: str) -> None:
        """Record that a stored fact came up again. That keeps it in mind, as recalling it does, and counts
        as a repeat once a day."""
        self.mark_recalled([fact_id])
        [metadata] = self.collection.get(ids=[fact_id], include=["metadatas"])["metadatas"]
        now = int(self.now())
        if now - as_int(metadata.get("last_heard_at", metadata.get("updated_at"))) >= _REPEAT_AFTER:
            self.collection.update(
                ids=[fact_id], metadatas=[{"repeats": as_int(metadata.get("repeats")) + 1, "last_heard_at": now}]
            )

    def mark_recalled(self, fact_ids: Iterable[str]) -> None:
        """Record that facts were used, e.g. put in a prompt. Unknown IDs are ignored."""
        ids = list(dict.fromkeys(fact_ids))
        if not ids:
            return
        now = int(self.now())
        found = self.collection.get(ids=ids, include=[])["ids"]
        if found:
            self.collection.update(ids=found, metadatas=[{"last_recalled_at": now} for _ in found])

    def _forget_previous_told_by(self, user_id: str) -> None:
        """Forget how facts read before they changed where this person had told it."""
        found = self.collection.get(include=["metadatas"])
        for id, metadata in zip(found["ids"], found["metadatas"]):
            if user_id in split_ids(metadata.get("previous_by", "")):
                self.collection.update(ids=[id], metadatas=[{"previous": "", "previous_until": 0, "previous_by": ""}])

    def _drop_least_recalled(self, facts: list, max_facts: int) -> int:
        """Delete all but max_facts of facts, the least recently recalled first, where what matters
        a lot goes later and trivia sooner (the oldest first among equals). Returns how many were
        deleted."""
        if max_facts < 0:
            raise ValueError("max_facts can't be negative")
        if len(facts) <= max_facts:
            return 0
        keep_last = sorted(facts, key=lambda f: (
            -self._staleness(f.last_recalled_at, f.importance, f.repeats), f.importance, f.created_at, f.id,
        ))
        drop = [f.id for f in keep_last[: len(facts) - max_facts]]
        self.collection.delete(ids=drop)
        return len(drop)

    def _require(self, fact_id: str) -> None:
        if not self.collection.get(ids=[fact_id], include=[])["ids"]:
            raise KeyError(fact_id)


def new_times(now: float) -> dict[str, int]:
    """The times a fact starts with. It counts as just recalled, so it isn't pruned straight away."""
    return {"created_at": int(now), "updated_at": int(now), "last_recalled_at": int(now)}


def replaced(old: str, new: str, now: float, told_by: Iterable[str] = ()) -> dict:
    """The metadata that keeps old, told by these people, when new takes its place. Empty if new only adds to
    it, as then nothing is lost."""
    if says_all_of(new, old):
        return {}
    return {"previous": old, "previous_until": int(now), "previous_by": join_ids(list(told_by))}


def find_exact(fact: str, stored: list[str]) -> int | None:
    """The index of fact in stored, ignoring case, spacing and a final full stop."""
    wanted = _normalize(fact)
    for index, text in enumerate(stored):
        if _normalize(text) == wanted:
            return index
    return None


def _normalize(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(".")


def as_int(value) -> int:
    # facts stored before the metadata were epoch ints have a str timestamp: treat them as old
    return value if isinstance(value, int) else 0


# Chroma metadata values are plain scalars here, so lists of user_ids are kept as one string
def join_ids(user_ids: list[str]) -> str:
    return "\n".join(user_ids)


def split_ids(joined: str) -> list[str]:
    return [user_id for user_id in joined.split("\n") if user_id]


def importance_of(metadata: dict) -> int:
    return metadata.get("importance", DEFAULT_IMPORTANCE)
