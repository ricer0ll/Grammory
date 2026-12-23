"""Tells facts people stated from ones a small model took from the bot's lines, though it's told not to."""

import re
from collections.abc import Iterable

# Too common, or too often added by the model itself, to show who a fact came from
_COMMON = set("""
about after again also always because been before being called calls could does doing done every from
have here into just like made make more most much need only other over said says should some still
than that their them then there these they thing this those today tomorrow very want were what when
where which while will with would yesterday your
minecraft discord server group game friends people
monday tuesday wednesday thursday friday saturday sunday
january february march april june july august september october november december
""".split())


def only_from_bot(fact: str, said_by_people: Iterable[str], said_by_bots: Iterable[str], names: Iterable[str]) -> bool:
    """Whether fact has a detail, a number or a telling word, that a bot said and no person did.
    names are the people and bots in the conversation, whose names don't count."""
    ignored = _words(names)
    return bool((_words([fact]) & _words(said_by_bots)) - _words(said_by_people) - ignored)


def _words(texts: Iterable[str]) -> set[str]:
    """Numbers, and the first 5 letters of words of 4 or more, so "restock" and "restocks" are the same"""
    found = set()
    for text in texts:
        for word in re.findall(r"\w+", text.lower()):
            if any(c.isdigit() for c in word):
                found.add(word)
            elif len(word) >= 4 and word not in _COMMON:
                found.add(word[:5])
    return found
