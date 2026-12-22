import re

import pytest

from gbnf import matches
from grammory.grammar import (
    FACTS_GRAMMAR, LINE_GRAMMAR, episodes_grammar, knowledge_grammar, reconcile_grammar,
)
from grammory.kobold import MAX_IMPRESSION, MAX_WEB, whole_sentences
from grammory.prompts import (
    EPISODES_SYSTEM_PROMPT,
    EXTRACT_FACTS_SYSTEM_PROMPT,
    EXTRACT_KNOWLEDGE_SYSTEM_PROMPT,
    IMPRESSION_SYSTEM_PROMPT,
    WEB_SYSTEM_PROMPT,
    RECONCILE_KNOWLEDGE_SYSTEM_PROMPT,
    RECONCILE_SYSTEM_PROMPT,
)

EVERYONE = ["alice", "bob", "carl", "dana", "eve", "frank", "gina", "hank"]


def answers(prompt: str, label: str) -> list[str]:
    found = re.findall(rf"^{label}: (.*)$", prompt, re.MULTILINE)
    assert found
    return found


@pytest.mark.parametrize("answer", answers(EXTRACT_FACTS_SYSTEM_PROMPT, "Output"))
def test_fact_examples_fit_the_grammar(answer):
    assert matches(FACTS_GRAMMAR, answer)


@pytest.mark.parametrize("answer", answers(EXTRACT_KNOWLEDGE_SYSTEM_PROMPT, "Output"))
def test_knowledge_examples_fit_the_grammar(answer):
    assert matches(knowledge_grammar(EVERYONE, ["sam"]), answer)


@pytest.mark.parametrize(
    "answer", answers(RECONCILE_SYSTEM_PROMPT, "Decision") + answers(RECONCILE_KNOWLEDGE_SYSTEM_PROMPT, "Decision")
)
def test_decision_examples_fit_the_grammar(answer):
    assert matches(reconcile_grammar(2), answer)


@pytest.mark.parametrize("answer", answers(EPISODES_SYSTEM_PROMPT, "Output"))
def test_episode_examples_fit_the_grammar(answer):
    assert matches(episodes_grammar(EVERYONE), answer)


def test_impression_example_fits():
    [answer] = answers(IMPRESSION_SYSTEM_PROMPT, "Output")
    assert matches(LINE_GRAMMAR, answer)
    assert whole_sentences(answer, MAX_IMPRESSION) == answer
    assert not matches(LINE_GRAMMAR, "bob [Note:] is nice")


def test_web_examples_fit():
    kept = [a for a in answers(WEB_SYSTEM_PROMPT, "Output") if a != "NOTHING"]
    assert kept
    for answer in kept:
        assert matches(LINE_GRAMMAR, answer)
        assert whole_sentences(answer, MAX_WEB) == answer


def test_what_the_grammars_rule_out():
    fact = '{"facts": [{"fact": "a \\"b\\" c", "importance": %s}]}'
    assert matches(FACTS_GRAMMAR, fact % 3)
    assert not matches(FACTS_GRAMMAR, fact % 4)
    assert not matches(FACTS_GRAMMAR, '{"facts": ["a"]}')
    said = '{"facts": [{"fact": "a", "said_by": "%s", "about": "the group", "importance": 1}]}'
    assert matches(knowledge_grammar(["bob"]), said % "bob")
    assert not matches(knowledge_grammar(["bob"]), said % "Miko")
    about_sam = (said % "bob").replace("the group", "sam")
    assert matches(knowledge_grammar(["bob"], ["sam"]), about_sam)
    assert not matches(knowledge_grammar(["bob"]), about_sam)
    assert not matches(knowledge_grammar(["bob"], ["sam"]), said % "sam")  # he didn't speak
    assert not matches(reconcile_grammar(2), "DELETE 3")

    episode = '{"episode": "a", "people": ["%s"], "importance": 1}'
    grammar = episodes_grammar(["bob"])
    assert matches(grammar, '{"episodes": [%s, %s]}' % ((episode % "bob",) * 2))
    assert not matches(grammar, '{"episodes": [%s, %s, %s]}' % ((episode % "bob",) * 3))
    assert not matches(grammar, '{"episodes": [%s]}' % (episode % "Miko"))
    assert not matches(grammar, '{"episodes": [{"episode": "a", "people": [], "importance": 1}]}')
