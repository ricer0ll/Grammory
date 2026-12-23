from collections.abc import Iterator

from .dataclasses import Message

DEFAULT_WINDOW_SIZE = 40
# Messages repeated from the end of the window before, so an answer isn't read without its question
DEFAULT_OVERLAP = 5


def windows(messages: list[Message], size: int, overlap: int = DEFAULT_OVERLAP) -> Iterator[tuple[list[Message], set[str]]]:
    """The conversation in windows of at most size messages, each with the user_ids of everyone who
    says something new in it. A window starts with the last overlap messages of the one before (at
    most a quarter of size): they're context, so someone who only speaks in them isn't new."""
    overlap = min(overlap, size // 4)
    start = 0
    while start < len(messages):
        begin = max(0, start - overlap)
        end = begin + size
        yield messages[begin:end], {message.user_id for message in messages[start:end]}
        start = end
