from dataclasses import dataclass

# How much a fact matters: 1 is trivia, 2 is ordinary, 3 matters a lot. Facts stored before facts were
# rated count as ordinary.
MIN_IMPORTANCE, DEFAULT_IMPORTANCE, MAX_IMPORTANCE = 1, 2, 3


@dataclass
class Fact:
    """A fact pulled out of a conversation."""

    text: str
    importance: int = DEFAULT_IMPORTANCE
