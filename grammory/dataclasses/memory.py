from dataclasses import dataclass, field

from .fact import DEFAULT_IMPORTANCE


@dataclass
class Memory:
    """A stored fact. Times are epoch seconds."""

    id: str
    user_id: str
    memory: str
    created_at: int
    updated_at: int
    last_recalled_at: int
    source: str = ""
    importance: int = DEFAULT_IMPORTANCE
    # user_ids of who told it, if it's hearsay. Empty when the person said it themselves.
    told_by: list[str] = field(default_factory=list)
    distance: float | None = None  # only set on search results
    # On how many later days it came up again
    repeats: int = 0
