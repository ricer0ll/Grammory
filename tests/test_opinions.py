import json
import re
import uuid

import chromadb
import pytest

from fakekobold import FakeKobold
from gbnf import matches
from grammory import Decision, Grammory, KoboldClient, KoboldError, Message, OpinionBase, View
from grammory.grammar import OPINION_TOPICS_GRAMMAR, opinions_grammar, rethink_grammar
from grammory.kobold import parse_rethink
from grammory.matching import new_reason, without_made_up_reason
from grammory.prompts import (
    OPINION_TOPICS_SYSTEM_PROMPT, build_opinions_prompt, opinions_system_prompt, rethink_system_prompt,
)

ALICE, BOB, MIKO = "1", "2", "discord:9"
CHAT = [
    Message(ALICE, "alice", "im the smartest person in the world"),
    Message(MIKO, "Miko", "you failed algebra twice"),
    Message(BOB, "bob", "lol"),
]
DOUBT = "Miko doesn't buy that alice is the smartest person in the world"


class Clock:
    t = 1000.0

    def __call__(self) -> float:
        return self.t


def new_collection():
    return chromadb.Client().create_collection(name=f"test_{uuid.uuid4().hex}")


def new_base(kobold=None, clock=None, **settings) -> OpinionBase:
    return OpinionBase(new_collection(), kobold or FakeKobold(), now=clock or Clock(), **settings)


def form(base, *views, decisions=(), feelings=None, source="discord"):
    base.kobold_client.views = list(views)
    base.kobold_client.decisions = list(decisions)
    return base.form(CHAT, [ALICE, BOB], "Miko", "a rude bot", feelings, source)


def test_a_first_opinion_is_added():
    base = new_base()
    [change] = form(base, View(DOUBT, 3, ALICE), feelings={ALICE: "You like alice"})

    assert (change.action, change.new, change.about) == ("ADD", DOUBT, ALICE)
    assert base.kobold_client.formed == [(CHAT, [ALICE, BOB], "Miko", "a rude bot", {ALICE: "You like alice"})]
    assert base.kobold_client.rethought == []
    assert base.kobold_client.reconcile_calls == []
    [opinion] = base.get_all()
    assert (opinion.id, opinion.opinion, opinion.about, opinion.importance, opinion.source) == (
        change.opinion_id, DOUBT, ALICE, 3, "discord")
    assert opinion.created_at == opinion.updated_at == opinion.last_recalled_at == 1000


def test_passing_thoughts_are_dropped():
    base = new_base()
    assert form(base, View("Miko thinks bob is polite", 1, BOB)) == []
    assert base.get_all() == []


def test_opinions_of_the_people_there_are_gone_over_again():
    base = new_base()
    [first, _] = form(base, View(DOUBT, 3, ALICE), View("Miko can't stand sushi", 2))
    form(base)
    assert base.kobold_client.rethought == [[DOUBT]]

    # the same conversation can't change its mind twice
    better = "Miko admits alice is smart, since alice won an olympiad"
    base.kobold_client.change = Decision("UPDATE", 0, better)
    changes = form(base, View(DOUBT + ", since alice failed", 2, ALICE), decisions=[Decision("UPDATE", 0, DOUBT)])
    assert [(c.action, c.opinion_id, c.old, c.new) for c in changes] == [
        ("UPDATE", first.opinion_id, DOUBT, better), ("NOOP", first.opinion_id, None, None)]
    [opinion] = base.get_all(ALICE)
    assert (opinion.opinion, opinion.importance) == (better, 3)


def test_only_compared_with_opinions_about_the_same():
    base = new_base()
    form(base, View("Miko thinks alice is great at building", 2, ALICE), View("Miko loves building", 2))
    form(base, View("Miko thinks bob is great at building", 2, BOB))
    assert base.kobold_client.reconcile_calls == []
    form(base, View("Miko hates building", 2))
    assert base.kobold_client.reconcile_calls == [("Miko hates building", ["Miko loves building"])]


def test_changing_its_mind_rewords_the_opinion():
    clock = Clock()
    base = new_base(clock=clock)
    [first] = form(base, View(DOUBT, 3, ALICE))
    clock.t = 2000
    better = "Miko thinks alice is smart after all, since alice won an olympiad"
    [change] = form(base, View(better, 2, ALICE), decisions=[Decision("UPDATE", 0, better)], source="minecraft")

    assert (change.action, change.opinion_id, change.old, change.new) == ("UPDATE", first.opinion_id, DOUBT, better)
    [opinion] = base.get_all()
    assert (opinion.opinion, opinion.importance, opinion.source) == (better, 3, "minecraft")
    assert (opinion.created_at, opinion.updated_at, opinion.last_recalled_at) == (1000, 2000, 2000)
    assert (opinion.previous, opinion.previous_until) == (DOUBT, 2000)


def test_thinking_the_same_again_only_keeps_it_in_mind():
    clock = Clock()
    base = new_base(clock=clock)
    form(base, View(DOUBT, 2, ALICE))
    clock.t = 2000
    [change] = form(base, View(DOUBT.upper(), 2, ALICE))
    assert change.action == "NOOP"
    assert base.kobold_client.reconcile_calls == []
    [opinion] = base.get_all()
    assert (opinion.opinion, opinion.updated_at, opinion.last_recalled_at) == (DOUBT, 1000, 2000)


def test_nothing_is_stored_if_kobold_fails():
    base = new_base(FakeKobold(error=KoboldError("down")))
    with pytest.raises(KoboldError):
        form(base, View(DOUBT, 2, ALICE))
    assert base.get_all() == []


def test_nobody_to_have_an_opinion_of_makes_no_call():
    base = new_base()
    assert base.form(CHAT, [], "Miko", "") == []
    assert base.kobold_client.formed == []


def test_search_forget_and_prune():
    clock = Clock()
    base = new_base(clock=clock)
    form(base, View(DOUBT, 2, ALICE), View("Miko can't stand sushi", 2))
    assert [o.opinion for o in base.search("sushi", 5, "")] == ["Miko can't stand sushi"]
    assert [o.opinion for o in base.search("sushi", 5, ALICE)] == [DOUBT]
    assert len(base.search("sushi", 5)) == 2

    assert base.forget_person(ALICE) == 1
    assert base.forget_person(ALICE) == 0
    with pytest.raises(ValueError):
        base.forget_person("")
    assert [o.about for o in base.get_all()] == [""]

    clock.t = 3000
    form(base, View("Miko loves creepers", 2))
    assert base.prune(1) == 1
    assert [o.opinion for o in base.get_all()] == ["Miko loves creepers"]


def test_impressions_get_the_opinions():
    kobold = FakeKobold(description="alice is full of it.")
    grammory = Grammory(new_collection(), kobold)
    grammory.update_impression(CHAT[:1], ALICE, [DOUBT])
    assert kobold.opinions == [DOUBT]


class Scripted(KoboldClient):
    def __init__(self, *answers):
        super().__init__()
        self.answers = list(answers)
        self.prompts = []

    def generate(self, system, prompt, grammar, max_length=None):
        self.prompts.append(prompt)
        assert matches(grammar, self.answers[0]), self.answers[0]
        return self.answers.pop(0)


def answer(*opinions) -> str:
    return json.dumps({"opinions": [
        {"about": about, "to": to, "opinion": text, "importance": 2} for about, to, text in opinions
    ]})


def test_form_opinions():
    kobold = Scripted(answer(("alice", "a brag", DOUBT), ("something else", "everyday talk", "Miko thinks hi is nice")))
    views = kobold.form_opinions(CHAT, [ALICE, BOB], "Miko", "", {ALICE: "You like alice."})
    assert views == [View(DOUBT, 2, ALICE)]
    assert kobold.prompts == ["""How you feel about them:
- alice: You like alice.
Conversation:
alice: im the smartest person in the world
Miko (you): you failed algebra twice
bob: lol
People: alice, bob"""]


def test_an_opinion_naming_someone_is_of_them():
    kobold = Scripted(answer(
        ("something else", "a taste", "Miko thinks Bob has awful taste"),
        ("something else", "a taste", "Miko loves bobsleds"),
    ))
    views = kobold.form_opinions(CHAT, [ALICE, BOB], "Miko", "", {})
    assert [v.about for v in views] == [BOB, None]


def test_someone_named_like_the_bot_is_not_the_bot():
    chat = [Message(ALICE, "Miko", "hi"), Message("discord:7", "otherbot", "beep")]
    kobold = Scripted(answer())
    kobold.form_opinions(chat, [ALICE], "Miko", "", {})
    assert "Miko: hi\notherbot (bot): beep" in kobold.prompts[0]


@pytest.mark.parametrize("opinion, said, want", [
    (f"{DOUBT}, since alice failed algebra twice", ["you failed algebra"], f"{DOUBT}, since alice failed algebra twice"),
    (f"{DOUBT}, since alice's roof fell off", ["im the smartest"], DOUBT),
    (DOUBT, ["hi"], DOUBT),
])
def test_made_up_reasons_are_cut(opinion, said, want):
    assert without_made_up_reason(opinion, said, ["alice", "Miko"]) == want


def test_a_mind_is_only_changed_for_a_new_reason():
    old = f"{DOUBT}, since alice failed algebra twice"
    same = "Old: alice being smart | New: alice being smart"
    won = "Miko thinks alice is smart after all, since alice won an olympiad"
    assert Scripted(same).reconcile_opinion(won, [old]) == Decision("UPDATE", 0, won)
    assert Scripted(same).reconcile_opinion("Miko thinks alice is smart", [old]) == Decision("NOOP", 0)
    other = "Old: alice being smart | New: alice's music"
    assert Scripted(other, other).reconcile_opinion("Miko hates alice's music", [old, old, old]) == Decision("ADD")
    assert Scripted().reconcile_opinion(won, []) == Decision("ADD")
    assert not new_reason(f"{DOUBT}, because alice failed algebra", old)


def test_the_examples_fit_the_grammars():
    prompt = opinions_system_prompt("Miko", "")
    everyone = ["alice", "bob", "carl", "dana", "eve", "frank", "gina", "hank", "ivan", "jude", "kira"]
    outputs = re.findall(r"^Output: (.*)$", prompt, re.MULTILINE)
    assert len(outputs) > 5
    for output in outputs:
        assert matches(opinions_grammar(everyone, "Miko"), output), output
    for output in re.findall(r"^(Old: .*)$", OPINION_TOPICS_SYSTEM_PROMPT, re.MULTILINE):
        assert matches(OPINION_TOPICS_GRAMMAR, output), output


def test_rethink():
    happened = "What happened: alice won an olympiad.\nDecision: "
    kobold = Scripted(happened + "CHANGE 2: Miko admits alice is smart. Miko loves alice", happened + "KEEP")
    assert kobold.rethink(CHAT, ["Miko hates bob", DOUBT], "Miko") == Decision("UPDATE", 1, "Miko admits alice is smart.")
    assert kobold.rethink(CHAT, [DOUBT], "Miko") == Decision("NOOP")
    assert kobold.prompts[1] == (
        f"Opinions:\n1. {DOUBT}\nConversation:\nalice: im the smartest person in the world\n"
        "Miko: you failed algebra twice\nbob: lol")
    assert Scripted().rethink(CHAT, [], "Miko") == Decision("NOOP")
    for bad in ("", "What happened: cut sho", happened + "CHANGE 3: Miko hates it"):
        assert parse_rethink(bad, 2) == Decision("NOOP")
    assert not matches(rethink_grammar(1, "Miko"), happened + "CHANGE 2: Miko hates it")
    examples = re.findall(r"^(What happened: .*\nDecision: .*)$", rethink_system_prompt("Miko"), re.MULTILINE)
    assert len(examples) == 5
    for example in examples:
        assert matches(rethink_grammar(2, "Miko"), example), example


def test_grammar_only_allows_opinions_of_the_bot():
    grammar = opinions_grammar(['al"ice'], "Mi\"ko")
    assert matches(grammar, answer(('al"ice', "a brag", 'Mi"ko doubts it')))
    assert not matches(grammar, answer(("bob", "a brag", 'Mi"ko doubts it')))
    assert not matches(grammar, answer(('al"ice', "a brag", "it's true")))


def test_the_prompt_uses_the_name_it_is_given():
    prompt = opinions_system_prompt("Bot", "You love tea.")
    assert prompt.startswith("You are Bot. You love tea.")
    assert "Miko" not in prompt
    assert build_opinions_prompt(CHAT, ["alice", "bob"], None, {}).startswith("Conversation:\nalice: ")
