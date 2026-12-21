"""Checks Grammory's extraction prompt against real model responses.

tools/promptcheck.py runs these cases against a live kobold and can record its responses;
tests/test_replay.py runs the same cases against the recordings, so no model is needed.
"""

import hashlib
import json
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from grammory import Decision, KoboldClient, Message

RECORDINGS_PATH = Path(__file__).resolve().parent.parent / "tests" / "testdata" / "recordings.json"

# A Sunday. Every message carries it, so the prompts are the same on every run.
FIXED_NOW = datetime(2026, 12, 20, 15, 4)


class NotRecorded(Exception):
    """No recording matches this call, e.g. because a prompt changed since it was recorded."""


@dataclass
class Recording:
    case: str
    system: str
    prompt: str
    grammar: str
    response: str

    def key(self) -> str:
        return _key(self.system, self.prompt, self.grammar)


def _key(system: str, prompt: str, grammar: str) -> str:
    h = hashlib.sha256()
    for part in (system, prompt, grammar):
        h.update(part.encode())
        h.update(b"\0")
    return h.hexdigest()


class Recorder(KoboldClient):
    """Passes calls through to a live kobold and keeps what it answered."""

    def __init__(self, url: str):
        super().__init__(url=url)
        self._lock = threading.Lock()
        self.current_case = ""
        self.recordings: list[Recording] = []

    def generate(self, system: str, prompt: str, grammar: str, max_length: int | None = None) -> str:
        response = super().generate(system, prompt, grammar, max_length)
        with self._lock:
            self.recordings.append(Recording(self.current_case, system, prompt, grammar, response))
        return response


class Replayer(KoboldClient):
    """Answers calls from recordings, never from the network."""

    def __init__(self, recordings: list[Recording]):
        super().__init__(url="http://replay.invalid")
        self.responses = {r.key(): r.response for r in recordings}

    def generate(self, system: str, prompt: str, grammar: str, max_length: int | None = None) -> str:
        try:
            return self.responses[_key(system, prompt, grammar)]
        except KeyError:
            raise NotRecorded() from None


def load(path: Path = RECORDINGS_PATH) -> list[Recording]:
    """Recordings saved by save. A missing file is no recordings."""
    if not path.exists():
        return []
    return [Recording(**r) for r in json.loads(path.read_text())]


def save(recordings: list[Recording], path: Path = RECORDINGS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(recordings, key=lambda r: r.case)
    path.write_text(json.dumps([asdict(r) for r in ordered], indent=2) + "\n")


@dataclass
class Case:
    name: str
    # makes the call(s) and returns what the code made of the answer, and what's wrong with it
    # ("" if it looks right)
    run: Callable[[KoboldClient], tuple[object, str]]


def extract(name: str, messages: list[Message], user_id: str, check: Callable[[list[str]], str]) -> Case:
    def run(kobold: KoboldClient) -> tuple[object, str]:
        facts = kobold.extract_facts(messages, user_id)
        return facts, check(facts) or _leaks_ids(facts, messages)

    return Case(name, run)


def reconcile(name: str, fact: str, existing: list[str], check: Callable[[Decision], str]) -> Case:
    def run(kobold: KoboldClient) -> tuple[object, str]:
        decision = kobold.reconcile(fact, existing)
        return decision, check(decision)

    return Case(name, run)


def _decides(*actions: str, index: int | None = None, text_mentions: str | None = None):
    """index is 1-based, as the model sees it."""

    def check(d: Decision) -> str:
        if d.action not in actions:
            return f"expected {' or '.join(actions)}"
        if index is not None and d.action != "ADD" and d.index != index - 1:
            return f"expected it to name stored fact {index}"
        if text_mentions and d.action == "UPDATE" and text_mentions.lower() not in (d.text or "").lower():
            return f"updated fact doesn't mention {text_mentions!r}"
        return ""

    return check


def _msg(user_id: str, name: str, content: str) -> Message:
    return Message(user_id=user_id, name=name, content=content, sent_at=FIXED_NOW)



def _leaks_ids(facts: list[str], messages: list[Message]) -> str:
    for fact in facts:
        for message in messages:
            if message.user_id in fact:
                return f"fact uses a user ID instead of a name: {fact!r}"
    return ""


def _empty(facts: list[str]) -> str:
    return "" if not facts else "expected no facts"


def _mentions(*all_of: str, none_of: tuple[str, ...] = ()) -> Callable[[list[str]], str]:
    def check(facts: list[str]) -> str:
        text = " ".join(facts).lower()
        for word in all_of:
            if word.lower() not in text:
                return f"no fact mentions {word!r}"
        for word in none_of:
            if word.lower() in text:
                return f"a fact mentions {word!r}, which isn't about the target"
        return ""

    return check


def _mentions_any(*any_of: str) -> Callable[[list[str]], str]:
    def check(facts: list[str]) -> str:
        text = " ".join(facts).lower()
        if any(word.lower() in text for word in any_of):
            return ""
        return f"no fact mentions any of {any_of!r}"

    return check


# Discord-style IDs, so a fact that uses one instead of the name stands out
A, B, C = "100000000000000001", "100000000000000002", "100000000000000003"
MIKO = "100000000000000009"

CASES = [
    extract(
        "attribution/mixed-group-chat",
        [
            _msg(A, "alice", "I'm vegetarian, so no burgers for me"),
            _msg(B, "bob", "lol fair. I'm going to play guitar later"),
            _msg(A, "alice", "you play guitar? since when"),
            _msg(B, "bob", "like 3 years now, mostly metal"),
        ],
        B,
        _mentions("guitar", none_of=("vegetarian",)),
    ),
    extract(
        "window/me-too",
        [
            _msg(A, "alice", "I've been learning piano lately"),
            _msg(B, "bob", "oh nice, me too"),
        ],
        B,
        _mentions("piano"),
    ),
    extract(
        "window/answer-to-question",
        [
            _msg(A, "alice", "where are you from bob?"),
            _msg(B, "bob", "texas, born and raised"),
        ],
        B,
        _mentions("texas"),
    ),
    extract(
        "nothing/small-talk",
        [
            _msg(A, "alice", "hi"),
            _msg(B, "bob", "hey what's up"),
            _msg(A, "alice", "not much lol"),
        ],
        B,
        _empty,
    ),
    extract(
        "nothing/jokes-hypotheticals-sarcasm",
        [
            _msg(B, "bob", "if I won the lottery I'd buy a whole island"),
            _msg(A, "alice", "same"),
            _msg(B, "bob", "I'm literally a dragon btw"),
            _msg(B, "bob", "oh yeah I LOVE mondays, best day of the week"),
        ],
        B,
        _empty,
    ),
    extract(
        "dates/yesterday",
        [
            _msg(B, "bob", "my birthday was yesterday!"),
            _msg(A, "alice", "happy late birthday!!"),
        ],
        B,
        # FIXED_NOW is Sunday, December 20, 2026
        _mentions_any("december 19", "dec 19", "12-19", "12/19", "19 december"),
    ),
    extract(
        "attribution/not-the-bot",
        [
            _msg(MIKO, "Miko", "cats are better than dogs, fight me"),
            _msg(B, "bob", "nah I have two dogs, dogs win"),
            _msg(MIKO, "Miko", "I'm a cat girl, I'm biased"),
        ],
        B,
        _mentions("dog", none_of=("cat girl",)),
    ),
    extract(
        "attribution/same-name",
        [
            _msg(A, "sam", "I work as a nurse"),
            _msg(C, "sam", "I'm a firefighter"),
        ],
        C,
        _mentions("firefighter", none_of=("nurse",)),
    ),

    reconcile(
        "reconcile/reworded-duplicate",
        "bob plays the guitar",
        ["bob is vegetarian", "bob plays guitar"],
        _decides("NOOP", index=2),
    ),
    reconcile(
        "reconcile/new-information",
        "bob has two dogs",
        ["bob plays guitar", "bob is from Texas"],
        _decides("ADD"),
    ),
    reconcile(
        "reconcile/contradiction",
        "bob moved to Ohio",
        ["bob plays guitar", "bob lives in Texas"],
        _decides("UPDATE", index=2, text_mentions="ohio"),
    ),
    reconcile(
        "reconcile/more-detail",
        "bob's favourite pizza is pepperoni",
        ["bob likes pizza"],
        # either keeps the detail
        _decides("UPDATE", "ADD", index=1, text_mentions="pepperoni"),
    ),
    reconcile(
        "reconcile/no-longer-true",
        "bob quit playing guitar",
        ["bob has a cat", "bob plays guitar"],
        # deleting it or rewording it ("bob used to play guitar") both drop the stale fact
        _decides("DELETE", "UPDATE", index=2),
    ),
    reconcile(
        "reconcile/same-topic-different-fact",
        "bob's favourite game is Minecraft",
        ["bob plays video games with friends on weekends"],
        _decides("ADD"),
    ),
]
