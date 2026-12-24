"""Checks on which stored fact a new one is about, since a small model often names the wrong one."""

import re

from .dataclasses import Decision

_COMMON = set("""
the and for are was were has have had its his her their they them this that with from into who whose
what when where there here now not but also just been being does did will would can could
every each about called named minecraft
january february march april may june july august september october november december
""".split())
_CHANGE = re.compile(
    r"\b(moved|moving|moves|now|no longer|anymore|any more|quit|stopped|gave up|cancell?ed|changed|switched|"
    r"renamed|rescheduled|instead|sold|broke up|left|ended|died|destroyed|gone)\b",
    re.IGNORECASE,
)
_REASON = re.compile(r"\b(?:since|because|after|for|when)\b(.+)", re.IGNORECASE | re.DOTALL)
_BECAUSE = re.compile(r"\b(?:since|because)\b(.+)", re.IGNORECASE | re.DOTALL)


def sounds_like_a_change(fact: str) -> bool:
    return _CHANGE.search(fact) is not None


def related(fact: str, stored: list[str]) -> list[int]:
    """The indexes of the stored facts that share a telling word with fact, those sharing most first"""
    scores = _scores(fact, stored)
    return sorted((i for i, score in enumerate(scores) if score), key=lambda i: -scores[i])


def says_all_of(fact: str, stored: str) -> bool:
    """Whether fact has every telling word of stored, so it only adds to it"""
    return not _words(stored) - _words(fact)


def same_topic(answer: str) -> bool:
    """Whether an answer to TOPICS_SYSTEM_PROMPT gives one topic for both"""
    match = re.fullmatch(r"Old: (.+) \| News?: (.+)", answer.strip())
    return match is not None and _plain(match[1]) == _plain(match[2])


def new_reason(opinion: str, stored: str) -> bool:
    """Whether opinion gives a reason that stored doesn't mention"""
    reason = _REASON.search(opinion)
    return reason is not None and bool(_words(reason[1]) - _words(stored))


def without_made_up_reason(opinion: str, said: list[str], names: list[str]) -> str:
    """opinion, without its reason if that shares nothing with what was said but the names of people"""
    reason = _BECAUSE.search(opinion)
    if reason is None or (_words(reason[1]) - _words(" ".join(names))) & _words(" ".join(said)):
        return opinion
    return opinion[: reason.start()].rstrip(" ,")


def _plain(topic: str) -> list[str]:
    return [word for word in re.findall(r"\w+", topic.lower()) if word not in ("the", "a", "an")]


def check_target(decision: Decision, fact: str, stored: list[str]) -> Decision:
    """decision, about the stored fact that shares most words with the new fact and its rewording. One
    that shares none with any of them is an ADD, and so is a NOOP that would lose something new."""
    if decision.action == "ADD":
        return decision
    scores = _scores(f"{fact} {decision.text or ''}", stored)
    best = max(scores)
    if not best:
        return Decision("ADD")
    index = decision.index if scores[decision.index] == best else scores.index(best)
    if decision.action == "NOOP" and _words(fact, 4) - _words(stored[index], 4):
        return Decision("ADD")
    return Decision(decision.action, index, decision.text)


def _scores(text: str, stored: list[str]) -> list[int]:
    each = [_words(s) for s in stored]
    # what they all share, like the person's name, tells nothing
    shared = set.intersection(*each) if len(each) > 1 else set()
    wanted = _words(text) - shared
    return [len(wanted & words) for words in each]


def _words(text: str, length: int = 5) -> set[str]:
    """The numbers, but for years, and the start of every telling word, so "play" and "plays" match"""
    return {
        word if word[0].isdigit() else word[:length]
        for word in re.findall(r"\w+", text.lower())
        if word not in _COMMON and not re.fullmatch(r"20\d\d", word) and (len(word) > 2 or word[0].isdigit())
    }
