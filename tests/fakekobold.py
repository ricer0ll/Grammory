from grammory import Decision, Fact, KoboldInterface, Message, Statement


class FakeKobold(KoboldInterface):
    """Returns canned facts per user (a str is one of ordinary importance) and scripted reconcile decisions, and records every call."""

    def __init__(
        self,
        facts: dict[str, list[str | Fact]] | None = None,
        decisions: list[Decision] | None = None,
        error: Exception | None = None,
        reconcile_error: Exception | None = None,
        statements: list[Statement] | None = None,
    ):
        self.facts = facts or {}
        self.decisions = list(decisions or [])
        self.error = error
        self.reconcile_error = reconcile_error
        self.statements = statements or []
        self.calls: list[tuple[list[Message], str | list[str]]] = []
        self.reconcile_calls: list[tuple[str, list[str]]] = []

    def extract_facts(self, messages: list[Message], user_id: str) -> list[Fact]:
        self.calls.append((list(messages), user_id))
        if self.error:
            raise self.error
        return [f if isinstance(f, Fact) else Fact(f) for f in self.facts.get(user_id, [])]

    def reconcile(self, fact: str, existing: list[str]) -> Decision:
        self.reconcile_calls.append((fact, list(existing)))
        if self.reconcile_error:
            raise self.reconcile_error
        return self.decisions.pop(0) if self.decisions else Decision("ADD")

    def extract_knowledge(self, messages: list[Message], user_ids: list[str]) -> list[Statement]:
        self.calls.append((list(messages), user_ids))
        if self.error:
            raise self.error
        return list(self.statements)

    def reconcile_knowledge(self, fact: str, existing: list[str]) -> Decision:
        return self.reconcile(fact, existing)
