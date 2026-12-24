import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import date

import requests
from pydantic import ValidationError

from .dataclasses import (
    DEFAULT_IMPORTANCE, MAX_IMPORTANCE, MIN_IMPORTANCE, Decision, Episode, Fact, Message, Statement, View,
)
from .grammar import (
    EVERYDAY, FACTS_GRAMMAR, GROUP, LINE_GRAMMAR, TOPICS_GRAMMAR, episodes_grammar, knowledge_grammar, opinions_grammar,
    OPINION_TOPICS_GRAMMAR, reconcile_grammar, rethink_grammar,
)
from .models import TextCompletionRequest, TextCompletionResponse
from .grounding import only_from_bot
from .matching import check_target, new_reason, related, same_topic, sounds_like_a_change, without_made_up_reason
from .prompts import (
    EPISODES_SYSTEM_PROMPT,
    EXTRACT_FACTS_SYSTEM_PROMPT,
    EXTRACT_KNOWLEDGE_SYSTEM_PROMPT,
    TOPICS_SYSTEM_PROMPT,
    build_topics_prompt,
    IMPRESSION_SYSTEM_PROMPT,
    NOTHING,
    OPINION_TOPICS_SYSTEM_PROMPT,
    RECONCILE_KNOWLEDGE_SYSTEM_PROMPT,
    RECONCILE_SYSTEM_PROMPT,
    WEB_SYSTEM_PROMPT,
    build_episodes_prompt,
    build_extract_prompt,
    build_impression_prompt,
    build_knowledge_prompt,
    build_opinions_prompt,
    build_opinion_topics_prompt,
    build_web_prompt,
    build_reconcile_prompt,
    build_rethink_prompt,
    opinions_system_prompt,
    rethink_system_prompt,
    speaker_labels,
)

log = logging.getLogger(__name__)

BOS_TOKEN = "{{[INPUT]}}"
EOS_TOKEN = "{{[OUTPUT]}}"
SYSTEM_BOS_TOKEN = "{{[SYSTEM]}}"

DEFAULT_TIMEOUT = 120.0
# A decision is a word and maybe one short sentence
RECONCILE_MAX_LENGTH = 120
IMPRESSION_MAX_LENGTH = 160
# Characters of an impression that are kept, cut at the end of a sentence
MAX_IMPRESSION = 400
WEB_MAX_LENGTH = 120
RETHINK_MAX_LENGTH = 160
# The same for what came out of a web search
MAX_WEB = 300


class KoboldError(Exception):
    """kobold couldn't be reached or sent back something that isn't a generation. Worth retrying
    the batch later."""


# Stored facts asked about, one call each, when a new fact sounds like a change
MAX_TOPIC_CHECKS = 2
TOPICS_MAX_LENGTH = 60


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
    def extract_knowledge(
        self, messages: list[Message], user_ids: list[str], people: dict[str, str] | None = None
    ) -> list[Statement]:
        """Extract facts from a conversation that aren't about who states them: general ones, and
        ones about somebody else, which can be the speakers and anyone in people (the names used for
        them in the conversation, to their user_ids). Only ones stated by the people in user_ids, the
        other messages being context. Returns [] when there's nothing to learn."""

    @abstractmethod
    def reconcile_knowledge(self, fact: str, existing: list[str]) -> Decision:
        """reconcile, for facts that aren't about one person."""

    @abstractmethod
    def extract_episodes(self, messages: list[Message], user_ids: list[str]) -> list[Episode]:
        """Sum up what happened in a conversation that's worth remembering. user_ids are the people in
        it, and everyone else is a bot. Returns [] when nothing did."""

    @abstractmethod
    def describe(
        self, messages: list[Message], facts: list[str], previous: str | None, opinions: list[str] = ()
    ) -> str:
        """Describe who the person who sent messages is, in 2-3 sentences, from what they said, the
        facts known about them, the previous description and the bot's opinions of them. Empty if the
        model gave none."""

    @abstractmethod
    def form_opinions(
        self, messages: list[Message], user_ids: list[str], name: str, persona: str, feelings: dict[str, str]
    ) -> list[View]:
        """What the bot called name, who is as persona says, thinks of a conversation: of the people in
        user_ids, or anything else that came up. feelings is how it feels about people, by user_id.
        Returns [] when it has no opinion."""

    @abstractmethod
    def rethink(self, messages: list[Message], opinions: list[str], name: str) -> Decision:
        """Which of the opinions of the bot called name a conversation shows to be wrong: an UPDATE of
        that one, or a NOOP if it has no reason to change its mind."""

    @abstractmethod
    def reconcile_opinion(self, opinion: str, existing: list[str]) -> Decision:
        """reconcile, for opinions of the bot: an ADD, UPDATE or NOOP. It only changes its mind for a
        reason it didn't have yet."""

    @abstractmethod
    def sum_up_search(self, query: str, results: str) -> str:
        """What a web search found out that's still worth knowing in weeks, in 1-2 sentences. Empty
        if that's nothing."""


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

    def extract_knowledge(
        self, messages: list[Message], user_ids: list[str], people: dict[str, str] | None = None
    ) -> list[Statement]:
        labels = speaker_labels(messages)
        speakers = {labels[user_id]: user_id for user_id in user_ids if user_id in labels}
        if not speakers:
            return []

        # a speaker's own label wins over someone else's name
        others = {name: user_id for name, user_id in (people or {}).items() if name not in labels.values()}
        prompt = build_knowledge_prompt(messages, list(speakers), self._conversation_date(messages), list(others))
        grammar = knowledge_grammar(list(speakers), list(others))
        text = self.generate(EXTRACT_KNOWLEDGE_SYSTEM_PROMPT, prompt, grammar)
        return _stated_by_people(parse_statements(text, speakers, others), messages, set(speakers.values()), labels)

    def reconcile(self, fact: str, existing: list[str]) -> Decision:
        return self._decide(RECONCILE_SYSTEM_PROMPT, fact, existing)

    def reconcile_knowledge(self, fact: str, existing: list[str]) -> Decision:
        return self._decide(RECONCILE_KNOWLEDGE_SYSTEM_PROMPT, fact, existing)

    def extract_episodes(self, messages: list[Message], user_ids: list[str]) -> list[Episode]:
        labels = speaker_labels(messages)
        speakers = {labels[user_id]: user_id for user_id in user_ids if user_id in labels}
        if not speakers:
            return []

        prompt = build_episodes_prompt(messages, list(speakers), self._conversation_date(messages))
        text = self.generate(EPISODES_SYSTEM_PROMPT, prompt, episodes_grammar(list(speakers)))
        return parse_episodes(text, speakers)

    def form_opinions(
        self, messages: list[Message], user_ids: list[str], name: str, persona: str, feelings: dict[str, str]
    ) -> list[View]:
        labels = speaker_labels(messages)
        people = {labels[user_id]: user_id for user_id in user_ids if user_id in labels}
        if not people:
            return []

        me = next((labels[m.user_id] for m in messages if m.user_id not in user_ids and m.name == name), None)
        felt = {label: feelings[user_id] for label, user_id in people.items() if user_id in feelings}
        prompt = build_opinions_prompt(messages, list(people), me, felt)
        text = self.generate(opinions_system_prompt(name, persona), prompt, opinions_grammar(list(people), name))
        said = [m.content for m in messages]
        views = parse_opinions(text, people)
        for view in views:
            view.text = without_made_up_reason(view.text, said, [name, *labels.values()])
        return views

    def rethink(self, messages: list[Message], opinions: list[str], name: str) -> Decision:
        if not opinions:
            return Decision("NOOP")
        text = self.generate(
            rethink_system_prompt(name), build_rethink_prompt(messages, opinions),
            rethink_grammar(len(opinions), name), RETHINK_MAX_LENGTH,
        )
        return parse_rethink(text, len(opinions))

    def reconcile_opinion(self, opinion: str, existing: list[str]) -> Decision:
        for index, stored in enumerate(existing[:MAX_TOPIC_CHECKS]):
            prompt = build_opinion_topics_prompt(opinion, stored)
            answer = self.generate(OPINION_TOPICS_SYSTEM_PROMPT, prompt, OPINION_TOPICS_GRAMMAR, TOPICS_MAX_LENGTH)
            if same_topic(answer):
                return Decision("UPDATE", index, opinion) if new_reason(opinion, stored) else Decision("NOOP", index)
        return Decision("ADD")

    def describe(
        self, messages: list[Message], facts: list[str], previous: str | None, opinions: list[str] = ()
    ) -> str:
        prompt = build_impression_prompt(messages, facts, previous, self.today(), opinions)
        text = self.generate(IMPRESSION_SYSTEM_PROMPT, prompt, LINE_GRAMMAR, IMPRESSION_MAX_LENGTH)
        return whole_sentences(text, MAX_IMPRESSION)

    def sum_up_search(self, query: str, results: str) -> str:
        text = self.generate(WEB_SYSTEM_PROMPT, build_web_prompt(query, results), LINE_GRAMMAR, WEB_MAX_LENGTH)
        if text.strip().rstrip(".").upper() == NOTHING:
            return ""
        return whole_sentences(text, MAX_WEB)

    def _decide(self, system: str, fact: str, existing: list[str]) -> Decision:
        if not existing:
            return Decision("ADD")
        prompt = build_reconcile_prompt(fact, existing)
        text = self.generate(system, prompt, reconcile_grammar(len(existing)), RECONCILE_MAX_LENGTH)
        return self._checked(parse_decision(text, len(existing)), fact, existing)

    def _checked(self, decision: Decision, fact: str, existing: list[str]) -> Decision:
        decision = check_target(decision, fact, existing)
        if decision.action != "ADD" or not sounds_like_a_change(fact):
            return decision
        # the model tends to miss that something changed, but can tell what each fact is about
        for index in related(fact, existing)[:MAX_TOPIC_CHECKS]:
            prompt = build_topics_prompt(fact, existing[index])
            if same_topic(self.generate(TOPICS_SYSTEM_PROMPT, prompt, TOPICS_GRAMMAR, TOPICS_MAX_LENGTH)):
                return Decision("UPDATE", index, fact)
        return decision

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


def _stated_by_people(
    statements: list[Statement], messages: list[Message], speakers: set[str], labels: dict[str, str]
) -> list[Statement]:
    """The statements without those that only a bot, anyone not in speakers, can have made"""
    people = [m.content for m in messages if m.user_id in speakers]
    bots = [m.content for m in messages if m.user_id not in speakers]
    kept = []
    for statement in statements:
        if only_from_bot(statement.fact, people, bots, labels.values()):
            log.info("dropped a fact only a bot stated: %r", statement.fact)
        else:
            kept.append(statement)
    return kept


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


def parse_statements(
    text: str, speakers: dict[str, str], others: dict[str, str] | None = None
) -> list[Statement]:
    """Read {"facts": [{"fact": ..., "said_by": ..., "about": ..., "importance": ...}, ...]} from the
    model. speakers maps the names it can use to user_ids, and others those of people who didn't
    speak."""
    people = {**(others or {}), **speakers}
    statements = []
    for item in _facts_list(text):
        fact = item.get("fact") if isinstance(item, dict) else None
        speaker = speakers.get(item.get("said_by")) if isinstance(item, dict) else None
        if not isinstance(fact, str) or speaker is None:
            log.warning("kobold gave a malformed statement: %r", item)
        elif fact.strip():
            statements.append(Statement(fact.strip(), speaker, _importance(item), people.get(item.get("about"))))
    return statements


def parse_episodes(text: str, speakers: dict[str, str]) -> list[Episode]:
    """Read {"episodes": [{"episode": ..., "people": [...], "importance": ...}, ...]} from the model.
    speakers maps the names it can use to user_ids."""
    episodes = []
    for item in _facts_list(text, "episodes"):
        episode = item.get("episode") if isinstance(item, dict) else None
        names = item.get("people") if isinstance(item, dict) else None
        people = [speakers[n] for n in dict.fromkeys(names) if n in speakers] if isinstance(names, list) else []
        if not isinstance(episode, str) or not people:
            log.warning("kobold gave a malformed episode: %r", item)
        elif episode.strip():
            episodes.append(Episode(episode.strip(), people, _importance(item)))
    return episodes


_RETHINK = re.compile(r"What happened: .+\nDecision: (?:KEEP|CHANGE (\d+): (.+))")


def parse_rethink(text: str, existing_count: int) -> Decision:
    """Read what the model answered to rethink. An answer that was cut short changes nothing."""
    match = _RETHINK.fullmatch(text.strip())
    if not match:
        log.warning("couldn't parse rethink answer: %r", text[:200])
    if not match or not match[1] or not 1 <= int(match[1]) <= existing_count:
        return Decision("NOOP")
    # the first sentence says it; more tends to ramble or be cut off
    return Decision("UPDATE", int(match[1]) - 1, re.split(r"(?<=[.!?])\s", match[2].strip())[0])


def parse_opinions(text: str, people: dict[str, str]) -> list[View]:
    """Read {"opinions": [{"about": ..., "to": ..., "opinion": ..., "importance": ...}, ...]} from the
    model, without the ones about everyday talk. people maps the names it can use to user_ids."""
    views = []
    for item in _facts_list(text, "opinions"):
        opinion = item.get("opinion") if isinstance(item, dict) else None
        if not isinstance(opinion, str) or not opinion.strip():
            log.warning("kobold gave a malformed opinion: %r", item)
            continue
        if item.get("to") == EVERYDAY:
            continue
        about = people.get(item.get("about"))
        if about is None:
            # one that names someone is of them, so it's forgotten with them
            about = next((id for label, id in people.items() if _names(opinion, label)), None)
        views.append(View(opinion.strip(), _importance(item), about))
    return views


def _names(text: str, name: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE) is not None


def whole_sentences(text: str, limit: int) -> str:
    """text cut to at most limit characters after the end of a sentence. Empty if not even one
    sentence fits."""
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", text.strip()) if m.end() <= limit]
    return text.strip()[: ends[-1]] if ends else ""


def _facts_list(text: str, key: str = "facts") -> list:
    """The list under key in the model's output. The grammar makes this valid JSON unless the output
    was cut short, which a retry won't fix, so malformed output is logged and gives no facts."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        log.warning("couldn't parse facts from kobold output: %r", text[:200])
        return []

    facts = data.get(key) if isinstance(data, dict) else None
    if not isinstance(facts, list):
        log.warning("kobold output has no %s list: %r", key, text[:200])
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
