from dataclasses import dataclass, field
from typing import Literal

from .decision import Action
from .fact import DEFAULT_IMPORTANCE


# A "fact" is something true, an "episode" something that happened in a conversation, and "web" what
# came out of a web search
Kind = Literal["fact", "episode", "web"]


@dataclass
class Episode:
    """Something that happened in a conversation, and the user_ids of the people in it."""

    text: str
    people: list[str]
    importance: int = DEFAULT_IMPORTANCE


@dataclass
class Statement:
    """A fact pulled out of a conversation, and the user_id of the person who stated it."""

    fact: str
    stated_by: str
    importance: int = DEFAULT_IMPORTANCE
    # user_id of the one person it's about, or None if it isn't about a person
    about: str | None = None


@dataclass
class KnowledgeFact:
    """A stored fact that isn't about one person. Times are epoch seconds."""

    id: str
    fact: str
    created_at: int
    updated_at: int
    last_recalled_at: int
    source: str = ""
    # user_ids of everyone who stated the fact as it now reads, or who's in the episode
    stated_by: list[str] = field(default_factory=list)
    importance: int = DEFAULT_IMPORTANCE
    kind: Kind = "fact"
    distance: float | None = None  # only set on search results
    # On how many later days it came up again
    repeats: int = 0
    # How it read before it changed, and until when. Empty and 0 if it never did.
    previous: str = ""
    previous_until: int = 0


@dataclass
class KnowledgeChange:
    """What KnowledgeBase.add did with one extracted fact."""

    action: Action
    fact: str  # the extracted fact
    stated_by: str
    knowledge_id: str | None = None  # the stored fact added, updated, deleted or duplicated
    old: str | None = None  # the stored fact's wording before UPDATE or DELETE
    new: str | None = None  # the stored fact's wording after ADD or UPDATE
    # Set when it's hearsay about this user_id, kept with their memories: knowledge_id is a memory's id
    about: str | None = None
