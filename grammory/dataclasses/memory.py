from dataclasses import dataclass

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
    distance: float | None = None  # only set on search results
