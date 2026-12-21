from grammory import Decision, KoboldInterface, Message


class FakeKobold(KoboldInterface):
    """Returns canned facts per user and scripted reconcile decisions, and records every call."""

    def __init__(
        self,
        facts: dict[str, list[str]] | None = None,
        decisions: list[Decision] | None = None,
        error: Exception | None = None,
        reconcile_error: Exception | None = None,
    ):
        self.facts = facts or {}
        self.decisions = list(decisions or [])
        self.error = error
        self.reconcile_error = reconcile_error
        self.calls: list[tuple[list[Message], str]] = []
        self.reconcile_calls: list[tuple[str, list[str]]] = []

    def extract_facts(self, messages: list[Message], user_id: str) -> list[str]:
        self.calls.append((list(messages), user_id))
        if self.error:
            raise self.error
        return list(self.facts.get(user_id, []))

    def reconcile(self, fact: str, existing: list[str]) -> Decision:
        self.reconcile_calls.append((fact, list(existing)))
        if self.reconcile_error:
            raise self.reconcile_error
        return self.decisions.pop(0) if self.decisions else Decision("ADD")
