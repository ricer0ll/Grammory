import json
from datetime import date, datetime

import pytest
import requests

from grammory import KoboldClient, KoboldError, Message
from grammory.grammar import FACTS_GRAMMAR
from grammory.kobold import BOS_TOKEN, EOS_TOKEN, SYSTEM_BOS_TOKEN, parse_facts
from grammory.prompts import EXTRACT_FACTS_SYSTEM_PROMPT


class FakeResponse:
    def __init__(self, text: str, status: int = 200):
        self.text = text
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


class FakeSession:
    """Stands in for requests.Session: returns one canned response (or raises) and keeps the
    requests it was sent."""

    def __init__(self, response: FakeResponse | None = None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.requests: list[dict] = []

    def post(self, url, json=None, timeout=None):
        self.requests.append({"url": url, "json": json, "timeout": timeout})
        if self.error:
            raise self.error
        return self.response


def generation(text: str) -> FakeResponse:
    return FakeResponse(json.dumps({"results": [{"text": text}]}))


CHAT = [Message("111", "alice", "where are you from?"), Message("222", "bob", "texas")]


def client(session, today=date(2026, 12, 20)) -> KoboldClient:
    return KoboldClient(url="http://kobold:5001", timeout=7, session=session, today=lambda: today)


def test_extract_facts_sends_one_constrained_request():
    session = FakeSession(generation('{"facts": ["bob is from Texas"]}'))

    facts = client(session).extract_facts(CHAT, "222")

    assert facts == ["bob is from Texas"]
    assert len(session.requests) == 1
    req = session.requests[0]
    assert req["url"] == "http://kobold:5001/api/v1/generate"
    assert req["timeout"] == 7
    assert req["json"]["grammar"] == FACTS_GRAMMAR
    assert req["json"]["memory"] == SYSTEM_BOS_TOKEN + EXTRACT_FACTS_SYSTEM_PROMPT
    prompt = req["json"]["prompt"]
    assert prompt.startswith(BOS_TOKEN + "Today is Sunday, December 20, 2026.")
    assert prompt.endswith("Target: bob" + EOS_TOKEN)
    assert "alice: where are you from?" in prompt


def test_date_comes_from_the_last_message_with_a_time():
    session = FakeSession(generation('{"facts": []}'))
    messages = [
        Message("1", "a", "x", sent_at=datetime(2026, 3, 1, 23, 59)),
        Message("2", "b", "y", sent_at=datetime(2026, 3, 2, 0, 1)),
        Message("1", "a", "z"),
    ]

    client(session).extract_facts(messages, "1")

    assert "Today is Monday, March 2, 2026." in session.requests[0]["json"]["prompt"]


def test_target_must_speak():
    with pytest.raises(ValueError):
        client(FakeSession(generation('{"facts": []}'))).extract_facts(CHAT, "333")


@pytest.mark.parametrize(
    "session",
    [
        FakeSession(error=requests.ConnectionError("refused")),
        FakeSession(error=requests.Timeout("slow")),
        FakeSession(FakeResponse("busy", status=503)),
        FakeSession(FakeResponse("<html>not json</html>")),
        FakeSession(FakeResponse('{"results": []}')),
    ],
    ids=["connection", "timeout", "http-error", "not-json", "no-results"],
)
def test_kobold_failures_raise_kobold_error(session):
    with pytest.raises(KoboldError):
        client(session).extract_facts(CHAT, "222")


@pytest.mark.parametrize(
    "text, want",
    [
        ('{"facts": ["a", "b"]}', ["a", "b"]),
        ('{"facts": []}', []),
        ('{"facts": [" a ", "", "  "]}', ["a"]),
        ('{"facts": ["a", 3, null]}', ["a"]),
        ('{"facts": ["cut off', []),
        ('{"other": []}', []),
        ('["a"]', []),
    ],
    ids=["facts", "empty", "blank", "non-strings", "truncated", "no-facts-key", "not-an-object"],
)
def test_parse_facts(text, want):
    assert parse_facts(text) == want


# --- reconcile ---

from grammory import Decision
from grammory.grammar import reconcile_grammar
from grammory.kobold import RECONCILE_MAX_LENGTH, parse_decision
from grammory.prompts import RECONCILE_SYSTEM_PROMPT


def test_reconcile_sends_numbered_facts_and_a_grammar_for_them():
    session = FakeSession(generation("UPDATE 2: bob lives in Ohio"))

    decision = client(session).reconcile("bob moved to Ohio", ["bob plays guitar", "bob lives in Texas"])

    assert decision == Decision("UPDATE", 1, "bob lives in Ohio")
    req = session.requests[0]["json"]
    assert req["memory"] == SYSTEM_BOS_TOKEN + RECONCILE_SYSTEM_PROMPT
    assert req["prompt"] == (
        BOS_TOKEN
        + "Stored facts:\n1. bob plays guitar\n2. bob lives in Texas\nNew fact: bob moved to Ohio"
        + EOS_TOKEN
    )
    assert req["grammar"] == reconcile_grammar(2)
    assert req["max_length"] == RECONCILE_MAX_LENGTH


def test_reconcile_with_nothing_stored_adds_without_a_call():
    session = FakeSession(error=AssertionError("no call expected"))

    assert client(session).reconcile("bob has a dog", []) == Decision("ADD")
    assert session.requests == []


def test_reconcile_failure_raises_kobold_error():
    with pytest.raises(KoboldError):
        client(FakeSession(error=requests.Timeout("slow"))).reconcile("x", ["y"])


def test_reconcile_grammar_only_allows_existing_facts():
    assert reconcile_grammar(3).splitlines() == [
        'root ::= "ADD" | "NOOP " id | "UPDATE " id ": " text | "DELETE " id',
        'id ::= "1" | "2" | "3"',
        r"text ::= [^\n]+",
    ]
    assert reconcile_grammar(0) == 'root ::= "ADD"'


@pytest.mark.parametrize(
    "text, want",
    [
        ("ADD", Decision("ADD")),
        ("NOOP 1", Decision("NOOP", 0)),
        ("DELETE 2", Decision("DELETE", 1)),
        ("UPDATE 2: bob lives in Ohio", Decision("UPDATE", 1, "bob lives in Ohio")),
        (" UPDATE 1:  spaced  \n", Decision("UPDATE", 0, "spaced")),
        ("DELETE 3", Decision("ADD")),  # no fact 3
        ("NOOP 0", Decision("ADD")),
        ("UPDATE 1: ", Decision("ADD")),
        ("MAYBE", Decision("ADD")),
        ("", Decision("ADD")),
    ],
    ids=["add", "noop", "delete", "update", "whitespace", "out-of-range", "zero", "empty-update",
         "garbage", "empty"],
)
def test_parse_decision(text, want):
    assert parse_decision(text, existing_count=2) == want
