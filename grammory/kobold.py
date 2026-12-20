import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import date

import requests
from pydantic import ValidationError

from .dataclasses import Message
from .grammar import FACTS_GRAMMAR
from .models import TextCompletionRequest, TextCompletionResponse
from .prompts import EXTRACT_FACTS_SYSTEM_PROMPT, build_extract_prompt

log = logging.getLogger(__name__)

BOS_TOKEN = "{{[INPUT]}}"
EOS_TOKEN = "{{[OUTPUT]}}"
SYSTEM_BOS_TOKEN = "{{[SYSTEM]}}"

DEFAULT_TIMEOUT = 120.0


class KoboldError(Exception):
    """kobold couldn't be reached or sent back something that isn't a generation. Worth retrying
    the batch later."""


class KoboldInterface(ABC):
    @abstractmethod
    def extract_facts(self, messages: list[Message], user_id: str) -> list[str]:
        """Extract facts about the user with user_id from a conversation. The other messages are
        context only. Returns [] when there's nothing to learn."""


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

    def extract_facts(self, messages: list[Message], user_id: str) -> list[str]:
        if not any(message.user_id == user_id for message in messages):
            raise ValueError(f"user {user_id!r} has no messages in the conversation")

        prompt = build_extract_prompt(messages, user_id, self._conversation_date(messages))
        text = self.generate(EXTRACT_FACTS_SYSTEM_PROMPT, prompt, FACTS_GRAMMAR)
        return parse_facts(text)

    def generate(self, system: str, prompt: str, grammar: str) -> str:
        """One GBNF-constrained text completion. Raises KoboldError if it fails."""
        request = TextCompletionRequest(
            memory=SYSTEM_BOS_TOKEN + system,
            prompt=BOS_TOKEN + prompt + EOS_TOKEN,
            grammar=grammar,
        )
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


def parse_facts(text: str) -> list[str]:
    """Read {"facts": [...]} from the model. The grammar makes this valid JSON unless the output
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
    return [fact.strip() for fact in facts if isinstance(fact, str) and fact.strip()]
