import json
from datetime import date, datetime

import pytest
import requests

from grammory import Fact, KoboldClient, KoboldError, Message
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
    session = FakeSession(generation('{"facts": [{"fact": "bob is from Texas", "importance": 3}]}'))

    facts = client(session).extract_facts(CHAT, "222")

    assert facts == [Fact("bob is from Texas", 3)]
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
        ('{"facts": [{"fact": "a", "importance": 1}, {"fact": "b", "importance": 3}]}', [Fact("a", 1), Fact("b", 3)]),
        ('{"facts": []}', []),
        ('{"facts": [{"fact": " a ", "importance": 2}, {"fact": "  ", "importance": 2}]}', [Fact("a")]),
        ('{"facts": [{"fact": "a"}, {"fact": "b", "importance": 9}, {"fact": 3}, "c", null]}', [Fact("a"), Fact("b")]),
        ('{"facts": [{"fact": "cut off', []),
        ('{"other": []}', []),
        ('["a"]', []),
    ],
    ids=["facts", "empty", "blank", "malformed", "truncated", "no-facts-key", "not-an-object"],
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


# --- knowledge ---

from grammory import Statement
from grammory.grammar import knowledge_grammar
from grammory.kobold import parse_statements
from grammory.prompts import EXTRACT_KNOWLEDGE_SYSTEM_PROMPT, RECONCILE_KNOWLEDGE_SYSTEM_PROMPT


def test_extract_knowledge_maps_names_back_to_user_ids():
    session = FakeSession(generation('{"facts": [{"fact": "The base is at 5, 5", "said_by": "sam (2)", "importance": 3}]}'))
    messages = [Message("1", "sam", "where's the base"), Message("2", "sam", "5, 5"), Message("9", "Miko", "ok")]

    found = client(session).extract_knowledge(messages, ["1", "2", "absent"])

    assert found == [Statement("The base is at 5, 5", "2", 3)]
    [req] = session.requests
    assert req["json"]["memory"] == SYSTEM_BOS_TOKEN + EXTRACT_KNOWLEDGE_SYSTEM_PROMPT
    assert req["json"]["grammar"] == knowledge_grammar(["sam", "sam (2)"])  # Miko can't be named
    assert req["json"]["prompt"].endswith("Miko (bot): ok\nSpeakers: sam, sam (2)\nPeople: sam, sam (2)" + EOS_TOKEN)


def test_extract_knowledge_tells_who_a_fact_is_about():
    answer = '{"facts": [%s]}' % ", ".join(
        '{"fact": "%s", "said_by": "sam", "about": "%s", "importance": 2}' % f
        for f in (("a", "the group"), ("b", "Rob"), ("c", "sam"), ("d", "bob"))
    )
    session = FakeSession(generation(answer))
    messages = [Message("1", "sam", "Rob moved"), Message("2", "bob", "nice")]

    # bob is a speaker, so his name stays his
    found = client(session).extract_knowledge(messages, ["1", "2"], {"Rob": "7", "bob": "8"})

    assert [(f.fact, f.about) for f in found] == [("a", None), ("b", "7"), ("c", "1"), ("d", "2")]
    [req] = session.requests
    assert req["json"]["grammar"] == knowledge_grammar(["sam", "bob"], ["Rob"])
    assert req["json"]["prompt"].endswith("Speakers: sam, bob\nPeople: sam, bob, Rob" + EOS_TOKEN)


def test_extract_knowledge_with_nobody_to_believe_makes_no_call():
    session = FakeSession(error=AssertionError("no call expected"))
    assert client(session).extract_knowledge(CHAT, []) == []


def test_reconcile_knowledge_uses_its_own_prompt():
    session = FakeSession(generation("UPDATE 1: The base is in the mesa"))

    decision = client(session).reconcile_knowledge("The base moved to the mesa", ["The base is in the plains"])

    assert decision == Decision("UPDATE", 0, "The base is in the mesa")
    assert session.requests[0]["json"]["memory"] == SYSTEM_BOS_TOKEN + RECONCILE_KNOWLEDGE_SYSTEM_PROMPT


def test_knowledge_grammar_escapes_names():
    [speaker] = [line for line in knowledge_grammar(["bob", 'a "b" \\ é']).splitlines() if line.startswith("speaker")]
    # the JSON strings "bob" and "a \"b\" \\ é", as GBNF literals
    assert speaker == r'''speaker ::= "\"bob\"" | "\"a \\\"b\\\" \\\\ é\""'''


@pytest.mark.parametrize(
    "text, want",
    [
        ('{"facts": [{"fact": " a ", "said_by": "bob"}, {"fact": "", "said_by": "bob"}]}', [Statement("a", "2")]),
        ('{"facts": [{"fact": "a", "said_by": "Miko"}, {"fact": 3, "said_by": "bob"}, "a"]}', []),
        ('{"facts": [{"fact": "cut o', []),
    ],
    ids=["blank", "malformed", "truncated"],
)
def test_parse_statements(text, want):
    assert parse_statements(text, {"bob": "2"}) == want


# --- episodes and impressions ---

from grammory import Episode
from grammory.grammar import LINE_GRAMMAR, episodes_grammar
from grammory.kobold import IMPRESSION_MAX_LENGTH, parse_episodes, whole_sentences
from grammory.prompts import EPISODES_SYSTEM_PROMPT, IMPRESSION_SYSTEM_PROMPT, MAX_LINE


def test_extract_episodes():
    session = FakeSession(generation(
        '{"episodes": [{"episode": "bob fell in lava", "people": ["bob", "bob"], "importance": 3}]}'
    ))
    messages = [Message("1", "bob", "x" * (MAX_LINE + 1)), Message("9", "Miko", "lol")]

    assert client(session).extract_episodes(messages, ["1"]) == [Episode("bob fell in lava", ["1"], 3)]

    [req] = session.requests
    assert req["json"]["memory"] == SYSTEM_BOS_TOKEN + EPISODES_SYSTEM_PROMPT
    assert req["json"]["grammar"] == episodes_grammar(["bob"])
    assert f"bob: {'x' * MAX_LINE}...\nMiko (bot): lol\nSpeakers: bob" in req["json"]["prompt"]


def test_parse_episodes_drops_what_is_malformed():
    text = '{"episodes": [{"episode": "a", "people": ["Miko"]}, {"episode": 3, "people": ["bob"]}, "a", {"episode": "b"}]}'
    assert parse_episodes(text, {"bob": "2"}) == []
    assert parse_episodes('{"facts": []}', {"bob": "2"}) == []


def test_describe():
    session = FakeSession(generation(" bob is a nurse. bob likes dogs. bob is al"))
    messages = [Message("2", "bob", "woof"), Message("2", "bob", "night shift again")]

    assert client(session).describe(messages, ["bob is a nurse"], "bob is quiet.") == "bob is a nurse. bob likes dogs."

    [req] = session.requests
    assert req["json"]["memory"] == SYSTEM_BOS_TOKEN + IMPRESSION_SYSTEM_PROMPT
    assert (req["json"]["grammar"], req["json"]["max_length"]) == (LINE_GRAMMAR, IMPRESSION_MAX_LENGTH)
    assert req["json"]["prompt"] == (
        BOS_TOKEN + "Today is Sunday, December 20, 2026.\nPerson: bob\nFacts:\n- bob is a nurse\nDescribed before: bob is quiet.\n"
        "Latest messages:\nwoof\nnight shift again" + EOS_TOKEN
    )
    client(session).describe(messages, [], None)
    assert "Facts:\n- none yet\nLatest messages:" in session.requests[1]["json"]["prompt"]


@pytest.mark.parametrize(
    "text, want",
    [("One. Two.", "One. Two."), ("One. Two. Three is long.", "One. Two."), ("v1.5 is out! ok", "v1.5 is out!"),
     ("no end", ""), ("", "")],
)
def test_whole_sentences(text, want):
    assert whole_sentences(text, 12) == want


# --- web searches ---

from grammory.kobold import WEB_MAX_LENGTH
from grammory.prompts import MAX_WEB_TEXT, WEB_SYSTEM_PROMPT


def test_sum_up_search():
    session = FakeSession(generation("Axolotls live 10 to 15 years. They ar"))

    assert client(session).sum_up_search("axolotl\nage", "a  b\n" + "x" * 3000) == "Axolotls live 10 to 15 years."

    [req] = session.requests
    assert req["json"]["memory"] == SYSTEM_BOS_TOKEN + WEB_SYSTEM_PROMPT
    assert (req["json"]["grammar"], req["json"]["max_length"]) == (LINE_GRAMMAR, WEB_MAX_LENGTH)
    assert req["json"]["prompt"] == (
        BOS_TOKEN + "Searched for: axolotl age\nText: a b " + "x" * (MAX_WEB_TEXT - 4) + EOS_TOKEN
    )
    for nothing in ("NOTHING", " NOTHING.", "Nothing"):
        assert client(FakeSession(generation(nothing))).sum_up_search("q", "r") == ""


def test_extract_knowledge_drops_what_only_the_bot_said():
    fact = '{"fact": "%s", "said_by": "bob", "about": "the group", "importance": 2}'
    answer = '{"facts": [%s, %s]}' % (fact % "The stronghold is at 1000, 2000", fact % "The base is at 5, 5")
    messages = [
        Message("2", "bob", "where's the stronghold? base is at 5, 5"),
        Message("9", "Miko", "1000, 2000"),
    ]

    found = client(FakeSession(generation(answer))).extract_knowledge(messages, ["2"])

    assert [f.fact for f in found] == ["The base is at 5, 5"]


@pytest.mark.parametrize("answer, want", [
    ("Old: where the base is | News: where base is", Decision("UPDATE", 0, "The base moved to the mesa")),
    ("Old: what the base is like | News: where the base is", Decision("ADD")),
])
def test_a_missed_change_is_asked_about(monkeypatch, answer, want):
    kobold = client(FakeSession())
    answers, prompts = iter(["ADD", answer]), []
    monkeypatch.setattr(kobold, "generate", lambda system, prompt, *rest: prompts.append(prompt) or next(answers))
    stored = ["The base is in the plains", "Movie night is every Friday"]

    assert kobold.reconcile_knowledge("The base moved to the mesa", stored) == want

    # only about the fact it's related to
    assert prompts[1:] == ["Old note: The base is in the plains\nNews: The base moved to the mesa"]
