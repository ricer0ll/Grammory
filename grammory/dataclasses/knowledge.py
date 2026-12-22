from dataclasses import dataclass, field

from .decision import Action
from .fact import DEFAULT_IMPORTANCE


@dataclass
class Statement:
    """A fact pulled out of a conversation, and the user_id of the person who stated it."""

    fact: str
    stated_by: str
    importance: int = DEFAULT_IMPORTANCE


@dataclass
class KnowledgeFact:
    """A stored fact that isn't about one person. Times are epoch seconds."""

    id: str
    fact: str
    created_at: int
    updated_at: int
    last_recalled_at: int
    source: str = ""
    # user_ids of everyone who stated the fact as it now reads
    stated_by: list[str] = field(default_factory=list)
    importance: int = DEFAULT_IMPORTANCE
    distance: float | None = None  # only set on search results


@dataclass
class KnowledgeChange:
    """What KnowledgeBase.add did with one extracted fact."""

    action: Action
    fact: str  # the extracted fact
    stated_by: str
    knowledge_id: str | None = None  # the stored fact added, updated, deleted or duplicated
    old: str | None = None  # the stored fact's wording before UPDATE or DELETE
    new: str | None = None  # the stored fact's wording after ADD or UPDATE
