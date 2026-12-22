import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import date

import requests
from pydantic import ValidationError

from .dataclasses import DEFAULT_IMPORTANCE, MAX_IMPORTANCE, MIN_IMPORTANCE, Decision, Fact, Message, Statement
from .grammar import FACTS_GRAMMAR, knowledge_grammar, reconcile_grammar
from .models import TextCompletionRequest, TextCompletionResponse
from .prompts import (
    EXTRACT_FACTS_SYSTEM_PROMPT,
    EXTRACT_KNOWLEDGE_SYSTEM_PROMPT,
    RECONCILE_KNOWLEDGE_SYSTEM_PROMPT,
    RECONCILE_SYSTEM_PROMPT,
    build_extract_prompt,
    build_knowledge_prompt,
    build_reconcile_prompt,
    speaker_labels,
)

log = logging.getLogger(__name__)

BOS_TOKEN = "{{[INPUT]}}"
EOS_TOKEN = "{{[OUTPUT]}}"
SYSTEM_BOS_TOKEN = "{{[SYSTEM]}}"

DEFAULT_TIMEOUT = 120.0
# A decision is a word and maybe one short sentence
RECONCILE_MAX_LENGTH = 120


class KoboldError(Exception):
    """kobold couldn't be reached or sent back something that isn't a generation. Worth retrying
    the batch later."""


class KoboldInterface(ABC):
    @abstractmethod
    def extract_facts(self, messages: list[Message], user_id: str) -> list[Fact]:
        """Extract facts about the user with user_id from a conversation. The other messages are
        context only. Returns [] when there's nothing to learn."""

    @abstractmethod
    def reconcile(self, fact: str, existing: list[str]) -> Decision:
        """Decide what to do with a new fact given the most similar stored facts: add it, update
        or delete one of them, or nothing. Decision.index points into existing."""

    @abstractmethod
    def extract_knowledge(self, messages: list[Message], user_ids: list[str]) -> list[Statement]:
        """Extract facts that aren't about one person from a conversation: only ones stated by the
        people in user_ids, the other messages being context. Returns [] when there's nothing to
        learn."""

    @abstractmethod
    def reconcile_knowledge(self, fact: str, existing: list[str]) -> Decision:
        """reconcile, for facts that aren't about one person."""


class KoboldClient(KoboldInterface):
    def __init__(
        self,
        url: str = "http://127.0.0.1:5001",
        timeout: float = DEFAULT_TIMEOUT,
        session: requests.Session | None = None,
        today: Callable[[], date] = date.today,
    ):
        self.url = url
        self.timeout = timeout
        self.session = session or requests.Session()
        self.today = today

    def extract_facts(self, messages: list[Message], user_id: str) -> list[Fact]:
        if not any(message.user_id == user_id for message in messages):
            raise ValueError(f"user {user_id!r} has no messages in the conversation")

        prompt = build_extract_prompt(messages, user_id, self._conversation_date(messages))
        text = self.generate(EXTRACT_FACTS_SYSTEM_PROMPT, prompt, FACTS_GRAMMAR)
        return parse_facts(text)

    def extract_knowledge(self, messages: list[Message], user_ids: list[str]) -> list[Statement]:
        labels = speaker_labels(messages)
        speakers = {labels[user_id]: user_id for user_id in user_ids if user_id in labels}
        if not speakers:
            return []

        prompt = build_knowledge_prompt(messages, list(speakers), self._conversation_date(messages))
        text = self.generate(EXTRACT_KNOWLEDGE_SYSTEM_PROMPT, prompt, knowledge_grammar(list(speakers)))
        return parse_statements(text, speakers)

    def reconcile(self, fact: str, existing: list[str]) -> Decision:
        return self._decide(RECONCILE_SYSTEM_PROMPT, fact, existing)

    def reconcile_knowledge(self, fact: str, existing: list[str]) -> Decision:
        return self._decide(RECONCILE_KNOWLEDGE_SYSTEM_PROMPT, fact, existing)

    def _decide(self, system: str, fact: str, existing: list[str]) -> Decision:
        if not existing:
            return Decision("ADD")
        prompt = build_reconcile_prompt(fact, existing)
        text = self.generate(system, prompt, reconcile_grammar(len(existing)), RECONCILE_MAX_LENGTH)
        return parse_decision(text, len(existing))

    def generate(self, system: str, prompt: str, grammar: str, max_length: int | None = None) -> str:
        """One GBNF-constrained text completion. Raises KoboldError if it fails."""
        request = TextCompletionRequest(
            memory=SYSTEM_BOS_TOKEN + system,
            prompt=BOS_TOKEN + prompt + EOS_TOKEN,
            grammar=grammar,
        )
        if max_length is not None:
            request.max_length = max_length
        try:
            response = self.session.post(
                self.url + "/api/v1/generate",
                json=request.model_dump(),
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as e:
            raise KoboldError(f"kobold request failed: {e}") from e

        try:
            parsed = TextCompletionResponse.model_validate_json(response.text)
        except ValidationError as e:
            raise KoboldError(f"unexpected response from kobold: {response.text[:200]!r}") from e
        if not parsed.results:
            raise KoboldError("kobold returned no results")
        return parsed.results[0].text

    def _conversation_date(self, messages: list[Message]) -> date:
        """The day the conversation ended, so "yesterday" means the day before it, not the day
        before the batch runs. Falls back to today."""
        for message in reversed(messages):
            if message.sent_at is not None:
                return message.sent_at.date()
        return self.today()


def parse_facts(text: str) -> list[Fact]:
    """Read {"facts": [{"fact": ..., "importance": ...}, ...]} from the model."""
    facts = []
    for item in _facts_list(text):
        fact = item.get("fact") if isinstance(item, dict) else None
        if not isinstance(fact, str):
            log.warning("kobold gave a malformed fact: %r", item)
        elif fact.strip():
            facts.append(Fact(fact.strip(), _importance(item)))
    return facts


def _importance(item: dict) -> int:
    value = item.get("importance")
    return value if value in range(MIN_IMPORTANCE, MAX_IMPORTANCE + 1) else DEFAULT_IMPORTANCE


def parse_statements(text: str, speakers: dict[str, str]) -> list[Statement]:
    """Read {"facts": [{"fact": ..., "said_by": ..., "importance": ...}, ...]} from the model. speakers maps the names
    it can use to user_ids."""
    statements = []
    for item in _facts_list(text):
        fact = item.get("fact") if isinstance(item, dict) else None
        speaker = speakers.get(item.get("said_by")) if isinstance(item, dict) else None
        if not isinstance(fact, str) or speaker is None:
            log.warning("kobold gave a malformed statement: %r", item)
        elif fact.strip():
            statements.append(Statement(fact.strip(), speaker, _importance(item)))
    return statements


def _facts_list(text: str) -> list:
    """The "facts" list in the model's output. The grammar makes this valid JSON unless the output
    was cut short, which a retry won't fix, so malformed output is logged and gives no facts."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        log.warning("couldn't parse facts from kobold output: %r", text[:200])
        return []

    facts = data.get("facts") if isinstance(data, dict) else None
    if not isinstance(facts, list):
        log.warning("kobold output has no facts list: %r", text[:200])
        return []
    return facts


_DECISION = re.compile(r"(ADD)|(NOOP|DELETE) (\d+)|(UPDATE) (\d+): (.+)", re.DOTALL)


def parse_decision(text: str, existing_count: int) -> Decision:
    """Read a reconcile decision. The grammar makes it well formed, so anything else is a bug or a
    cut-off answer: it's logged and the fact is added, so nothing is lost (a duplicate is the worst
    case)."""
    match = _DECISION.fullmatch(text.strip())
    if not match:
        log.warning("couldn't parse reconcile decision: %r", text[:200])
        return Decision("ADD")

    if match[1]:
        return Decision("ADD")
    action = match[2] or match[4]
    index = int(match[3] or match[5]) - 1
    if not 0 <= index < existing_count:
        log.warning("reconcile decision names a fact that doesn't exist: %r", text[:200])
        return Decision("ADD")
    if action == "UPDATE":
        new_text = match[6].strip()
        if not new_text:
            return Decision("ADD")
        return Decision("UPDATE", index, new_text)
    return Decision(action, index)
