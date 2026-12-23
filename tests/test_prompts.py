from datetime import date, datetime

from grammory import Message
from grammory.prompts import build_extract_prompt, build_knowledge_prompt, format_date, speaker_labels


def test_prompt_uses_names_not_ids():
    messages = [Message("111", "alice", "hi"), Message("222", "bob", "hey")]

    prompt = build_extract_prompt(messages, "222", date(2026, 12, 20))

    assert prompt == (
        "Today is Sunday, December 20, 2026.\n"
        "Conversation:\n"
        "alice: hi\n"
        "bob: hey\n"
        "Target: bob"
    )
    assert "111" not in prompt and "222" not in prompt


def test_a_conversation_over_several_days_shows_the_dates():
    messages = [
        Message("1", "alice", "undated"),
        Message("1", "alice", "my birthday was yesterday", datetime(2026, 12, 18, 23, 0)),
        Message("2", "bob", "nice", datetime(2026, 12, 18, 23, 5)),
        Message("2", "bob", "movie tomorrow?", datetime(2026, 12, 20, 9, 0)),
    ]

    assert build_extract_prompt(messages, "1", date(2026, 12, 20)) == (
        "Today is Sunday, December 20, 2026.\n"
        "Conversation:\n"
        "alice: undated\n"
        "--- Friday, December 18, 2026 ---\n"
        "alice: my birthday was Thursday, December 17, 2026\n"
        "bob: nice\n"
        "--- Sunday, December 20, 2026 ---\n"
        "bob: movie Monday, December 21, 2026?\n"
        "Target: alice"
    )
    assert "---" not in build_extract_prompt(messages[:3], "1", date(2026, 12, 18))


def test_same_names_are_told_apart():
    messages = [
        Message("1", "sam", "a"),
        Message("2", "sam", "b"),
        Message("1", "sam", "c"),
        Message("3", "sam (2)", "d"),
    ]

    assert speaker_labels(messages) == {"1": "sam", "2": "sam (2)", "3": "sam (2) (2)"}
    assert build_extract_prompt(messages, "2", date(2026, 1, 1)).endswith("Target: sam (2)")


def test_format_date_has_no_leading_zero():
    assert format_date(date(2026, 3, 5)) == "Thursday, March 5, 2026"


def test_knowledge_prompt_lists_whose_word_counts():
    messages = [Message("9", "Miko", "hi"), Message("1", "alice", "base is at 5, 5")]

    assert build_knowledge_prompt(messages, ["alice", "bob"], date(2026, 12, 20)) == (
        "Today is Sunday, December 20, 2026.\n"
        "Conversation:\n"
        "Miko (bot): hi\n"
        "alice: base is at 5, 5\n"
        "Speakers: alice, bob\n"
        "People: alice, bob"
    )
    assert build_knowledge_prompt(messages, ["alice"], date(2026, 12, 20), ["sam"]).endswith("Speakers: alice\nPeople: alice, sam")
