from datetime import date

from grammory import Message
from grammory.prompts import build_extract_prompt, format_date, speaker_labels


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
