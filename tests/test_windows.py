from grammory import Message
from grammory.windows import windows


def chat(n: int, speaker="1") -> list[Message]:
    return [Message(speaker, "x", str(i)) for i in range(n)]


def spans(messages, *args) -> list[tuple[int, int]]:
    return [(int(w[0].content), int(w[-1].content)) for w, _ in windows(messages, *args)]


def test_windows_overlap_and_cover_everything():
    assert spans(chat(100), 40, 5) == [(0, 39), (35, 74), (70, 99)]


def test_no_window_is_only_overlap():
    assert spans(chat(40), 40, 5) == [(0, 39)]
    assert spans(chat(41), 40, 5) == [(0, 39), (35, 40)]
    assert spans([], 40, 5) == []


def test_small_windows_barely_overlap():
    assert spans(chat(4), 1) == [(0, 0), (1, 1), (2, 2), (3, 3)]
    assert spans(chat(7), 4) == [(0, 3), (3, 6)]


def test_someone_who_only_speaks_in_the_overlap_is_not_new():
    messages = chat(39) + [Message("2", "bob", "39")] + [Message("1", "x", "40")]
    assert [new for _, new in windows(messages, 40, 5)] == [{"1", "2"}, {"1"}]
