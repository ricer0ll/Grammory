from grammory import KoboldInterface, Message


class FakeKobold(KoboldInterface):
    """Returns canned facts per user and records every call."""

    def __init__(self, facts: dict[str, list[str]] | None = None, error: Exception | None = None):
        self.facts = facts or {}
        self.error = error
        self.calls: list[tuple[list[Message], str]] = []

    def extract_facts(self, messages: list[Message], user_id: str) -> list[str]:
        self.calls.append((list(messages), user_id))
        if self.error:
            raise self.error
        return list(self.facts.get(user_id, []))
