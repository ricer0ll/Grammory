import uuid
from dataclasses import replace
from datetime import date, datetime

import chromadb
import pytest

from grammory import Decision, Episode, Grammory, KnowledgeBase, KoboldError, Message, Statement
from fakekobold import FakeKobold

ALICE, BOB, MIKO = "1", "2", "discord:9"


class Clock:
    t = 1000.0

    def __call__(self) -> float:
        return self.t


def new_collection():
    return chromadb.Client().create_collection(name=f"test_{uuid.uuid4().hex}")


def new_base(kobold=None, window_size=40, clock=None, memories=None) -> KnowledgeBase:
    return KnowledgeBase(
        new_collection(), kobold or FakeKobold(), window_size=window_size, now=clock or Clock(), memories=memories
    )


CHAT = [
    Message(ALICE, "alice", "where's the base"),
    Message(MIKO, "Miko", "no idea"),
    Message(BOB, "bob", "in the plains"),
]


def learn(base, fact, stated_by=BOB, decision=None, source="discord"):
    base.kobold_client.statements = [Statement(fact, stated_by)]
    base.kobold_client.decisions = [decision] if decision else []
    [change] = base.add(CHAT, [ALICE, BOB], source=source)
    return change


def test_first_fact_is_added_without_reconciling():
    kobold = FakeKobold()
    base = new_base(kobold)

    change = learn(base, "The base is in the plains")

    assert (change.action, change.new, change.stated_by) == ("ADD", "The base is in the plains", BOB)
    assert kobold.calls == [(CHAT, [ALICE, BOB])]  # Miko's line is context, her word doesn't count
    assert kobold.reconcile_calls == []
    [fact] = base.get_all()
    assert (fact.id, fact.fact, fact.source, fact.stated_by) == (change.knowledge_id, change.new, "discord", [BOB])
    assert fact.created_at == fact.updated_at == fact.last_recalled_at == 1000


def test_one_call_per_window_with_a_speaker_in_it():
    kobold = FakeKobold()
    base = new_base(kobold, window_size=1)

    base.add(CHAT, [ALICE, BOB, "absent"])

    assert [user_ids for _, user_ids in kobold.calls] == [[ALICE], [BOB]]


def test_update_replaces_the_wording_and_who_stated_it():
    clock = Clock()
    kobold = FakeKobold()
    base = new_base(kobold, clock=clock)
    learn(base, "The base is in the plains")
    clock.t = 2000

    change = learn(base, "The base moved to the mesa", ALICE,
                   Decision("UPDATE", 0, "The base is in the mesa"), source="minecraft")

    assert (change.action, change.old, change.new) == ("UPDATE", "The base is in the plains", "The base is in the mesa")
    assert kobold.reconcile_calls == [("The base moved to the mesa", ["The base is in the plains"])]
    [fact] = base.get_all()
    assert (fact.fact, fact.source, fact.stated_by) == ("The base is in the mesa", "minecraft", [ALICE])
    assert (fact.created_at, fact.updated_at) == (1000, 2000)


def test_repeating_a_fact_adds_the_speaker():
    kobold = FakeKobold()
    clock = Clock()
    base = new_base(kobold, clock=clock)
    learn(base, "The base is in the plains")
    clock.t = 2000

    assert learn(base, "the base is in the plains.", ALICE).action == "NOOP"
    assert learn(base, "the base is in the plains", ALICE).action == "NOOP"
    assert kobold.reconcile_calls == []  # word for word, so kobold isn't asked
    learn(base, "Our base is on the plains", "3", Decision("NOOP", 0))

    [fact] = base.get_all()
    assert fact.stated_by == [BOB, ALICE, "3"]
    assert (fact.updated_at, fact.last_recalled_at) == (1000, 2000)
    assert fact.source == "discord"


def test_what_is_no_longer_true_is_reworded_until_who_said_it_is_forgotten():
    base = new_base()
    learn(base, "Movie night is every Friday", BOB)

    change = learn(base, "Movie night is cancelled for good", ALICE, Decision("DELETE", 0))

    assert (change.action, change.old) == ("UPDATE", "Movie night is every Friday")
    [fact] = base.get_all()
    assert (fact.fact, fact.previous, fact.previous_until) == (
        "Movie night is cancelled for good", "Movie night is every Friday", 1000)
    assert base.forget_speaker(BOB) == 0
    [fact] = base.get_all()
    assert (fact.fact, fact.previous, fact.previous_until) == ("Movie night is cancelled for good", "", 0)


def test_extraction_failure_stores_nothing_and_raises():
    base = new_base(FakeKobold(error=KoboldError("down")))
    with pytest.raises(KoboldError):
        base.add(CHAT, [ALICE])
    assert base.get_all() == []


def test_search_gives_distances():
    base = new_base()
    learn(base, "The base is in the plains")
    learn(base, "Movie night is every Friday")

    [closest] = base.search("Movie night is every Friday", n_results=1)

    assert closest.fact == "Movie night is every Friday"
    assert closest.distance == pytest.approx(0, abs=1e-3)
    assert len(base.search("anything", n_results=10)) == 2


def test_forget_speaker_only_deletes_what_nobody_else_said():
    base = new_base()
    learn(base, "The base is in the plains", BOB)
    learn(base, "Movie night is every Friday", BOB)
    learn(base, "Movie night is every Friday", ALICE)
    learn(base, "Griefing is not allowed", ALICE)

    assert base.forget_speaker(BOB) == 1

    assert [(k.fact, k.stated_by) for k in base.get_all()] == [
        ("Movie night is every Friday", [ALICE]),
        ("Griefing is not allowed", [ALICE]),
    ]
    assert base.forget_speaker(BOB) == 0


def test_prune_mark_recalled_and_delete():
    clock = Clock()
    base = new_base(clock=clock)
    ids = []
    for fact in ("The base is in the plains", "Movie night is every Friday", "Griefing is not allowed"):
        ids.append(learn(base, fact).knowledge_id)
        clock.t += 100
    base.mark_recalled([ids[0], "missing"])

    assert base.prune(2) == 1
    assert [k.id for k in base.get_all()] == [ids[0], ids[2]]
    assert base.prune(2) == 0

    base.delete(ids[2])
    with pytest.raises(KeyError):
        base.delete(ids[2])
    assert base.delete_idle(1301) == 1
    assert base.get_all() == []


def test_episodes_are_dated_and_kept_with_the_facts():
    kobold = FakeKobold(episodes=[Episode("bob fell in lava", [BOB, ALICE], 3)])
    base = new_base(kobold)
    late = [Message(BOB, "bob", "AAAA", datetime(2026, 12, 20, 23, 0)), Message(ALICE, "alice", "lol", datetime(2026, 12, 21, 0, 5))]

    [added] = base.add_episodes(late, [ALICE, BOB], source="minecraft")

    assert kobold.calls == [(late, [ALICE, BOB])]
    [stored] = base.get_all()
    assert stored == added
    assert (stored.fact, stored.kind) == ("On Sunday, December 20, 2026: bob fell in lava", "episode")
    assert (stored.stated_by, stored.source, stored.importance) == ([BOB, ALICE], "minecraft", 3)
    assert base.search("lava")[0].id == added.id

    [undated] = base.add_episodes(CHAT, [ALICE, BOB])
    assert undated.fact == "bob fell in lava"


def test_search_episodes_by_day():
    kobold = FakeKobold()
    base = new_base(kobold)
    for day, text, people in ((18, "bob fell in lava", [BOB]), (19, "alice won", [ALICE]), (20, "they fought", [ALICE, BOB])):
        kobold.episodes = [Episode(text, people)]
        base.add_episodes([replace(m, sent_at=datetime(2026, 12, day, 12)) for m in CHAT], [ALICE, BOB])
    kobold.episodes = [Episode("nobody knows when", [BOB])]
    base.add_episodes([replace(m, sent_at=None) for m in CHAT], [ALICE, BOB])
    learn(base, "Movie night is every Friday")
    found = lambda **by: sorted(e.fact.split(": ")[-1] for e in base.search_episodes("what happened", 10, **by))

    assert found() == ["alice won", "bob fell in lava", "nobody knows when", "they fought"]
    assert found(days=(date(2026, 12, 18), date(2026, 12, 19))) == ["alice won", "bob fell in lava"]
    assert found(days=(date(2026, 12, 21), date(2026, 12, 21))) == []
    [closest] = base.search_episodes("On Friday, December 18, 2026: bob fell in lava", 1)
    assert closest.fact == "On Friday, December 18, 2026: bob fell in lava"
    assert [k.fact for k in base.search("lava", 10, episodes=False)] == ["Movie night is every Friday"]


def test_learning_never_changes_an_episode():
    kobold = FakeKobold(episodes=[Episode("the base blew up", [BOB])])
    base = new_base(kobold)
    base.add_episodes(CHAT, [BOB])

    assert learn(base, "the base blew up").action == "ADD"  # not even a word for word duplicate
    assert kobold.reconcile_calls == []
    learn(base, "The base is rebuilt")
    assert kobold.reconcile_calls == [("The base is rebuilt", ["the base blew up"])]  # the fact alone
    assert [k.kind for k in base.get_all()] == ["episode", "fact", "fact"]


def test_forget_speaker_deletes_the_episodes_they_are_in():
    kobold = FakeKobold(episodes=[Episode("bob and alice fought", [BOB, ALICE]), Episode("alice won", [ALICE])])
    base = new_base(kobold)
    base.add_episodes(CHAT, [ALICE, BOB])

    assert base.forget_speaker(BOB) == 1
    assert [k.fact for k in base.get_all()] == ["alice won"]


def test_episode_failure_stores_nothing_and_raises():
    base = new_base(FakeKobold(error=KoboldError("down")))
    with pytest.raises(KoboldError):
        base.add_episodes(CHAT, [ALICE])
    assert base.get_all() == []


def test_what_people_say_about_others_goes_to_their_memories():
    kobold = FakeKobold(statements=[
        Statement("The base is in the plains", BOB),
        Statement("alice got a job", BOB, 3, about=ALICE),
        Statement("bob likes tea", BOB, about=BOB),  # add_user_fact's to learn
    ])
    memories = Grammory(new_collection(), kobold)
    base = new_base(kobold, memories=memories)

    changes = base.add(CHAT, [ALICE, BOB], source="discord", people={"Al": ALICE})

    assert kobold.people == {"Al": ALICE}
    assert [(c.fact, c.about) for c in changes] == [("The base is in the plains", None), ("alice got a job", ALICE)]
    assert [k.fact for k in base.get_all()] == ["The base is in the plains"]
    [memory] = memories.get_all(ALICE)
    assert memory.id == changes[1].knowledge_id
    assert (memory.memory, memory.told_by, memory.importance, memory.source) == ("alice got a job", [BOB], 3, "discord")
    assert memories.get_all(BOB) == []

    # forgetting what bob said covers it
    assert base.forget_speaker(BOB) == 2
    assert memories.get_all(ALICE) == []


def test_without_memories_facts_about_people_are_dropped():
    base = new_base(FakeKobold(statements=[Statement("alice got a job", BOB, about=ALICE)]))
    assert base.add(CHAT, [ALICE, BOB]) == []
    assert base.get_all() == []


def test_web_notes():
    kobold = FakeKobold(note="Axolotls live 10 to 15 years.")
    base = new_base(kobold)
    day = date(2026, 12, 22)

    note = base.add_web("Axolotl  age", "results", day, source="discord")

    assert kobold.searches == [("Axolotl  age", "results")]
    assert (note.fact, note.kind) == ("Looked up on Tuesday, December 22, 2026: Axolotls live 10 to 15 years.", "web")
    assert (note.stated_by, note.importance, note.source) == ([], 1, "discord")

    # what people say is never compared with it, nor changes it
    assert learn(base, "Axolotls live forever").action == "ADD"
    assert kobold.reconcile_calls == []

    kobold.note = "Axolotls live 12 years."
    again = base.add_web("axolotl age", "newer", day)
    assert [k.id for k in base.get_all() if k.kind == "web"] == [again.id]

    kobold.note = ""  # nothing worth keeping: what was known stays
    assert base.add_web("axolotl age", "ads", day) is None
    assert len(base.get_all()) == 2
    assert base.forget_speaker(ALICE) == 0
