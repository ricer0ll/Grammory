from grammory import Decision, Episode, Fact, KoboldInterface, Message, Statement, View


class FakeKobold(KoboldInterface):
    """Returns canned facts per user (a str is one of ordinary importance) and scripted reconcile decisions, and records every call."""

    def __init__(
        self,
        facts: dict[str, list[str | Fact]] | None = None,
        decisions: list[Decision] | None = None,
        error: Exception | None = None,
        reconcile_error: Exception | None = None,
        statements: list[Statement] | None = None,
        episodes: list[Episode] | None = None,
        description: str = "",
        note: str = "",
        views: list[View] | None = None,
    ):
        self.facts = facts or {}
        self.decisions = list(decisions or [])
        self.error = error
        self.reconcile_error = reconcile_error
        self.statements = statements or []
        self.episodes = episodes or []
        self.description = description
        self.note = note
        self.views = views or []
        self.formed: list[tuple] = []
        self.rethought: list[list[str]] = []
        self.change: Decision | None = None
        self.opinions: list[str] = []
        self.searches: list[tuple[str, str]] = []
        self.described: list[tuple[list[Message], list[str], str | None]] = []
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

    def extract_knowledge(
        self, messages: list[Message], user_ids: list[str], people: dict[str, str] | None = None
    ) -> list[Statement]:
        self.calls.append((list(messages), user_ids))
        self.people = people
        if self.error:
            raise self.error
        return list(self.statements)

    def reconcile_knowledge(self, fact: str, existing: list[str]) -> Decision:
        return self.reconcile(fact, existing)

    def extract_episodes(self, messages: list[Message], user_ids: list[str]) -> list[Episode]:
        self.calls.append((list(messages), user_ids))
        if self.error:
            raise self.error
        return list(self.episodes)

    def form_opinions(self, messages, user_ids, name, persona, feelings) -> list[View]:
        self.formed.append((list(messages), user_ids, name, persona, feelings))
        if self.error:
            raise self.error
        return list(self.views)

    def rethink(self, messages, opinions, name) -> Decision:
        self.rethought.append(list(opinions))
        return self.change or Decision("NOOP")

    def reconcile_opinion(self, opinion: str, existing: list[str]) -> Decision:
        return self.reconcile(opinion, existing)

    def describe(
        self, messages: list[Message], facts: list[str], previous: str | None, opinions: list[str] = ()
    ) -> str:
        self.opinions = list(opinions)
        self.described.append((list(messages), facts, previous))
        if self.error:
            raise self.error
        return self.description

    def sum_up_search(self, query: str, results: str) -> str:
        self.searches.append((query, results))
        if self.error:
            raise self.error
        return self.note
