import re

import pytest

from gbnf import matches
from grammory.grammar import FACTS_GRAMMAR, knowledge_grammar, reconcile_grammar
from grammory.prompts import (
    EXTRACT_FACTS_SYSTEM_PROMPT,
    EXTRACT_KNOWLEDGE_SYSTEM_PROMPT,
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
    assert matches(knowledge_grammar(EVERYONE), answer)


@pytest.mark.parametrize(
    "answer", answers(RECONCILE_SYSTEM_PROMPT, "Decision") + answers(RECONCILE_KNOWLEDGE_SYSTEM_PROMPT, "Decision")
)
def test_decision_examples_fit_the_grammar(answer):
    assert matches(reconcile_grammar(2), answer)


def test_what_the_grammars_rule_out():
    fact = '{"facts": [{"fact": "a \\"b\\" c", "importance": %s}]}'
    assert matches(FACTS_GRAMMAR, fact % 3)
    assert not matches(FACTS_GRAMMAR, fact % 4)
    assert not matches(FACTS_GRAMMAR, '{"facts": ["a"]}')
    said = '{"facts": [{"fact": "a", "said_by": "%s", "importance": 1}]}'
    assert matches(knowledge_grammar(["bob"]), said % "bob")
    assert not matches(knowledge_grammar(["bob"]), said % "Miko")
    assert not matches(reconcile_grammar(2), "DELETE 3")
