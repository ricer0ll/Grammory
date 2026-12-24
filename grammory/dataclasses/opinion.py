from dataclasses import dataclass

from .decision import Action
from .fact import DEFAULT_IMPORTANCE


@dataclass
class View:
    """An opinion the bot came away from a conversation with."""

    text: str
    importance: int = DEFAULT_IMPORTANCE
    # user_id of the person it's about, or None if it's about anything else
    about: str | None = None


@dataclass
class Opinion:
    """A stored opinion of the bot's. Times are epoch seconds."""

    id: str
    opinion: str
    created_at: int
    updated_at: int
    last_recalled_at: int
    source: str = ""
    importance: int = DEFAULT_IMPORTANCE
    # user_id of the person it's about. Empty if it's about anything else.
    about: str = ""
    distance: float | None = None  # only set on search results
    # On how many later days it came up again
    repeats: int = 0
    # How it read before it changed, and until when. Empty and 0 if it never did.
    previous: str = ""
    previous_until: int = 0


@dataclass
class OpinionChange:
    """What OpinionBase.form did with one opinion."""

    action: Action
    opinion: str  # as it came out of the conversation
    about: str = ""
    opinion_id: str | None = None  # the stored opinion added, updated or kept
    old: str | None = None  # the stored opinion's wording before UPDATE
    new: str | None = None  # the stored opinion's wording after ADD or UPDATE
