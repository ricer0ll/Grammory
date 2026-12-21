from dataclasses import dataclass
from typing import Literal

Action = Literal["ADD", "UPDATE", "DELETE", "NOOP"]


@dataclass
class Decision:
    """What to do with a new fact, given the similar facts already stored.

    index points into the list of existing facts the decision was made against (for UPDATE,
    DELETE, and a NOOP that names the fact it duplicates). text is the fact's new wording for
    UPDATE.
    """

    action: Action
    index: int | None = None
    text: str | None = None


@dataclass
class MemoryChange:
    """What add_user_fact did with one extracted fact."""

    user_id: str
    action: Action
    fact: str  # the extracted fact
    memory_id: str | None = None  # the stored fact added, updated, deleted or duplicated
    old: str | None = None  # the stored fact's wording before UPDATE or DELETE
    new: str | None = None  # the stored fact's wording after ADD or UPDATE
