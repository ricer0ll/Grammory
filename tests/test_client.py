import uuid

import chromadb
import pytest

from grammory import Decision, Fact, Grammory, KoboldError, MemoryChange, Message
from fakekobold import FakeKobold

ALICE, BOB, MIKO = "1", "2", "9"


class Clock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def new_grammory(kobold, window_size=40, clock=None) -> tuple[Grammory, chromadb.Collection]:
    collection = chromadb.Client().create_collection(name=f"test_{uuid.uuid4().hex}")
    grammory = Grammory(
        collection=collection, kobold_client=kobold, window_size=window_size, now=clock or Clock()
    )
    return grammory, collection


def stored(collection) -> list[tuple[str, str]]:
    got = collection.get()
    return sorted((m["user_id"], d) for d, m in zip(got["documents"], got["metadatas"]))


GROUP_CHAT = [
    Message(ALICE, "alice", "I'm vegetarian"),
    Message(BOB, "bob", "I play guitar"),
    Message(MIKO, "Miko", "I like cats"),
]


# --- extraction ---

def test_facts_are_stored_against_the_user_they_are_about():
    kobold = FakeKobold({ALICE: ["alice is vegetarian"], BOB: ["bob plays guitar"]})
    grammory, collection = new_grammory(kobold)

    changes = grammory.add_user_fact(GROUP_CHAT, user_ids=[ALICE, BOB])

    assert [(c.user_id, c.action, c.new) for c in changes] == [
        (ALICE, "ADD", "alice is vegetarian"),
        (BOB, "ADD", "bob plays guitar"),
    ]
    assert stored(collection) == [(ALICE, "alice is vegetarian"), (BOB, "bob plays guitar")]


def test_one_call_per_user_with_the_whole_conversation():
    kobold = FakeKobold()
    grammory, _ = new_grammory(kobold)

    grammory.add_user_fact(GROUP_CHAT, user_ids=[ALICE, BOB])

    assert [user_id for _, user_id in kobold.calls] == [ALICE, BOB]
    for messages, _ in kobold.calls:
        assert messages == GROUP_CHAT


def test_everyone_who_speaks_is_a_target_by_default():
    kobold = FakeKobold()
    grammory, _ = new_grammory(kobold)

    grammory.add_user_fact(GROUP_CHAT + [Message(ALICE, "alice", "again")])

    assert [user_id for _, user_id in kobold.calls] == [ALICE, BOB, MIKO]


def test_long_conversations_are_read_in_windows():
    messages = [Message(ALICE, "alice", f"a{i}") for i in range(3)] + [Message(BOB, "bob", "b")]
    kobold = FakeKobold()
    grammory, _ = new_grammory(kobold, window_size=2)

    grammory.add_user_fact(messages)

    # window 1 is alice only; window 2 has both
    assert [(len(m), user_id) for m, user_id in kobold.calls] == [(2, ALICE), (2, ALICE), (2, BOB)]


def test_targets_with_no_messages_are_skipped():
    kobold = FakeKobold()
    grammory, _ = new_grammory(kobold)

    grammory.add_user_fact(GROUP_CHAT, user_ids=["nobody"])

    assert kobold.calls == []


def test_nothing_learned_stores_nothing():
    grammory, collection = new_grammory(FakeKobold())

    assert grammory.add_user_fact(GROUP_CHAT) == []
    assert grammory.add_user_fact([]) == []
    assert stored(collection) == []


def test_extraction_failure_stores_nothing_and_raises():
    grammory, collection = new_grammory(FakeKobold(error=KoboldError("down")))

    with pytest.raises(KoboldError):
        grammory.add_user_fact(GROUP_CHAT)
    assert stored(collection) == []


def test_settings_must_be_positive():
    collection = chromadb.Client().create_collection(name=f"test_{uuid.uuid4().hex}")
    with pytest.raises(ValueError):
        Grammory(collection, FakeKobold(), window_size=0)
    with pytest.raises(ValueError):
        Grammory(collection, FakeKobold(), reconcile_candidates=0)


# --- reconcile ---

def seed(grammory, user_id, *facts, source="") -> list[str]:
    """Store facts directly, skipping kobold."""
    return [grammory._insert(user_id, fact, source) for fact in facts]


def test_first_fact_for_a_user_skips_reconcile():
    kobold = FakeKobold({BOB: ["bob plays guitar"]})
    grammory, _ = new_grammory(kobold)
    seed(grammory, ALICE, "alice plays guitar")  # someone else's facts don't count

    grammory.add_user_fact(GROUP_CHAT, user_ids=[BOB])

    assert kobold.reconcile_calls == []


def test_new_fact_is_reconciled_against_the_users_similar_facts():
    kobold = FakeKobold({BOB: ["bob plays the guitar"]}, decisions=[Decision("ADD")])
    grammory, _ = new_grammory(kobold)
    seed(grammory, BOB, "bob plays guitar", "bob is from Texas")
    seed(grammory, ALICE, "alice plays guitar")

    grammory.add_user_fact(GROUP_CHAT, user_ids=[BOB])

    [(fact, existing)] = kobold.reconcile_calls
    assert fact == "bob plays the guitar"
    assert sorted(existing) == ["bob is from Texas", "bob plays guitar"]
    assert existing[0] == "bob plays guitar"  # most similar first


def test_candidates_are_capped():
    kobold = FakeKobold({BOB: ["bob fact"]}, decisions=[Decision("NOOP", 0)])
    grammory, _ = new_grammory(kobold)
    grammory.reconcile_candidates = 2
    seed(grammory, BOB, "a", "b", "c")

    grammory.add_user_fact(GROUP_CHAT, user_ids=[BOB])

    assert len(kobold.reconcile_calls[0][1]) == 2


def test_exact_duplicate_is_a_noop_without_asking_kobold():
    kobold = FakeKobold({BOB: ["Bob plays  guitar."]})
    grammory, collection = new_grammory(kobold)
    [existing_id] = seed(grammory, BOB, "bob plays guitar")

    [change] = grammory.add_user_fact(GROUP_CHAT, user_ids=[BOB])

    assert change == MemoryChange(BOB, "NOOP", "Bob plays  guitar.", memory_id=existing_id)
    assert kobold.reconcile_calls == []
    assert stored(collection) == [(BOB, "bob plays guitar")]


def test_noop_keeps_what_is_stored():
    kobold = FakeKobold({BOB: ["bob plays the guitar"]}, decisions=[Decision("NOOP", 0)])
    grammory, collection = new_grammory(kobold)
    [existing_id] = seed(grammory, BOB, "bob plays guitar")

    [change] = grammory.add_user_fact(GROUP_CHAT, user_ids=[BOB])

    assert (change.action, change.memory_id) == ("NOOP", existing_id)
    assert stored(collection) == [(BOB, "bob plays guitar")]


def test_repeating_a_fact_counts_as_recalling_it():
    clock = Clock(1000)
    grammory, _ = new_grammory(FakeKobold({BOB: ["bob plays guitar"]}), clock=clock)
    seed(grammory, BOB, "bob plays guitar")
    clock.t = 2000

    grammory.add_user_fact(GROUP_CHAT, user_ids=[BOB])

    [memory] = grammory.get_all(BOB)
    assert (memory.updated_at, memory.last_recalled_at) == (1000, 2000)


def test_a_fact_heard_on_other_days_lasts_longer():
    day = 24 * 60 * 60
    clock = Clock(0)
    grammory, _ = new_grammory(FakeKobold(), clock=clock)
    seed(grammory, BOB, "once")
    repeats = []
    for clock.t in (0, 60, day, day + 60, 2 * day):  # only another day counts
        say(grammory, "bob plays guitar", Decision("ADD"))
        repeats.append([m.repeats for m in grammory.get_all(BOB) if m.memory != "once"])
    assert repeats == [[0], [0], [1], [1], [2]]

    [once] = [m.id for m in grammory.get_all(BOB) if m.memory == "once"]
    grammory.mark_recalled([once])
    clock.t += 120
    assert grammory.delete_idle(before=clock.t - 100) == 1
    assert [m.memory for m in grammory.get_all(BOB)] == ["bob plays guitar"]  # lasts 150


def test_update_rewrites_the_fact_in_place():
    clock = Clock(1000)
    kobold = FakeKobold({BOB: ["bob moved to Ohio"]}, decisions=[Decision("UPDATE", 0, "bob lives in Ohio")])
    grammory, collection = new_grammory(kobold, clock=clock)
    [existing_id] = seed(grammory, BOB, "bob lives in Texas", source="minecraft")
    clock.t = 2000

    [change] = grammory.add_user_fact(GROUP_CHAT, user_ids=[BOB], source="discord")

    assert change == MemoryChange(
        BOB, "UPDATE", "bob moved to Ohio", memory_id=existing_id,
        old="bob lives in Texas", new="bob lives in Ohio",
    )
    [memory] = grammory.get_all(BOB)
    assert (memory.id, memory.memory) == (existing_id, "bob lives in Ohio")
    assert (memory.created_at, memory.updated_at, memory.last_recalled_at) == (1000, 2000, 2000)
    assert memory.source == "discord"


def test_what_is_no_longer_true_is_reworded():
    kobold = FakeKobold({BOB: ["bob quit guitar"]}, decisions=[Decision("DELETE", 0)])
    grammory, _ = new_grammory(kobold)
    [existing_id] = seed(grammory, BOB, "bob plays guitar")

    [change] = grammory.add_user_fact(GROUP_CHAT, user_ids=[BOB])

    assert (change.action, change.memory_id, change.old) == ("UPDATE", existing_id, "bob plays guitar")
    [memory] = grammory.get_all(BOB)
    assert (memory.memory, memory.previous) == ("bob quit guitar", "bob plays guitar")


def test_a_replaced_fact_keeps_how_it_read():
    clock = Clock(1000)
    grammory, _ = new_grammory(FakeKobold(), clock=clock)
    say(grammory, "bob lives in Texas")
    before = lambda: [(m.memory, m.previous, m.previous_until) for m in grammory.get_all(BOB)]
    assert before() == [("bob lives in Texas", "", 0)]

    clock.t = 2000
    say(grammory, "bob moved to Ohio", Decision("UPDATE", 0, "bob lives in Ohio"))
    assert before() == [("bob lives in Ohio", "bob lives in Texas", 2000)]

    clock.t = 3000  # only adds to it, so there's nothing new to keep
    say(grammory, "bob lives in Columbus", Decision("UPDATE", 0, "bob lives in Columbus, Ohio"))
    assert before() == [("bob lives in Columbus, Ohio", "bob lives in Texas", 2000)]


def test_facts_in_one_batch_see_each_other():
    kobold = FakeKobold({BOB: ["bob plays guitar", "bob plays guitar"]})
    grammory, collection = new_grammory(kobold)

    changes = grammory.add_user_fact(GROUP_CHAT, user_ids=[BOB])

    assert [c.action for c in changes] == ["ADD", "NOOP"]
    assert stored(collection) == [(BOB, "bob plays guitar")]


def test_retrying_a_batch_does_not_duplicate():
    kobold = FakeKobold({BOB: ["bob plays guitar"]})
    grammory, collection = new_grammory(kobold)

    grammory.add_user_fact(GROUP_CHAT, user_ids=[BOB])
    grammory.add_user_fact(GROUP_CHAT, user_ids=[BOB])

    assert stored(collection) == [(BOB, "bob plays guitar")]


def test_reconcile_failure_keeps_earlier_changes_and_raises():
    kobold = FakeKobold({ALICE: ["alice is vegetarian"], BOB: ["bob plays guitar"]},
                        reconcile_error=KoboldError("down"))
    grammory, collection = new_grammory(kobold)
    seed(grammory, BOB, "bob has a cat")

    with pytest.raises(KoboldError):
        grammory.add_user_fact(GROUP_CHAT, user_ids=[ALICE, BOB])
    assert stored(collection) == [(ALICE, "alice is vegetarian"), (BOB, "bob has a cat")]


def test_new_facts_get_epoch_metadata_and_source():
    kobold = FakeKobold({BOB: ["bob plays guitar"]})
    grammory, _ = new_grammory(kobold, clock=Clock(1234.9))

    grammory.add_user_fact(GROUP_CHAT, user_ids=[BOB], source="discord")

    [memory] = grammory.get_all(BOB)
    assert (memory.created_at, memory.updated_at, memory.last_recalled_at) == (1234, 1234, 1234)
    assert memory.source == "discord"
    assert memory.distance is None


# --- management ---

def test_get_all_is_one_users_facts_oldest_first():
    clock = Clock(10)
    grammory, _ = new_grammory(FakeKobold(), clock=clock)
    seed(grammory, BOB, "second")
    clock.t = 5
    seed(grammory, BOB, "first")
    seed(grammory, ALICE, "not bob's")

    assert [m.memory for m in grammory.get_all(BOB)] == ["first", "second"]
    assert grammory.get_all("nobody") == []


def test_update_and_delete():
    clock = Clock(10)
    grammory, _ = new_grammory(FakeKobold(), clock=clock)
    keep, drop = seed(grammory, BOB, "bob likes tea", "bob likes coffee")
    clock.t = 20

    grammory.update(keep, "bob likes green tea")
    grammory.delete(drop)

    [memory] = grammory.get_all(BOB)
    assert (memory.id, memory.memory, memory.updated_at) == (keep, "bob likes green tea", 20)
    with pytest.raises(KeyError):
        grammory.update("missing", "x")
    with pytest.raises(KeyError):
        grammory.delete(drop)


def test_delete_all_forgets_one_user():
    grammory, collection = new_grammory(FakeKobold())
    seed(grammory, BOB, "a", "b")
    seed(grammory, ALICE, "c")

    assert grammory.delete_all(BOB) == 2
    assert grammory.delete_all(BOB) == 0
    assert stored(collection) == [(ALICE, "c")]


def test_mark_recalled():
    clock = Clock(10)
    grammory, _ = new_grammory(FakeKobold(), clock=clock)
    recalled, other = seed(grammory, BOB, "a", "b")
    clock.t = 99

    grammory.mark_recalled([recalled, recalled, "missing"])
    grammory.mark_recalled([])

    times = {m.id: m.last_recalled_at for m in grammory.get_all(BOB)}
    assert times == {recalled: 99, other: 10}


def test_prune_drops_the_least_recently_recalled():
    clock = Clock(10)
    grammory, _ = new_grammory(FakeKobold(), clock=clock)
    old, mid, new = seed(grammory, BOB, "old", "mid", "new")
    seed(grammory, ALICE, "alice's")
    clock.t = 50
    grammory.mark_recalled([old])  # recalled lately, so it stays
    clock.t = 40
    grammory.mark_recalled([new])

    assert grammory.prune(BOB, 2) == 1
    assert sorted(m.memory for m in grammory.get_all(BOB)) == ["new", "old"]
    assert grammory.prune(BOB, 2) == 0
    assert len(grammory.get_all(ALICE)) == 1
    with pytest.raises(ValueError):
        grammory.prune(BOB, -1)


def test_importance_is_kept_and_only_goes_up():
    kobold = FakeKobold({BOB: [Fact("bob is a nurse", 1)]})
    grammory, collection = new_grammory(kobold)
    grammory.add_user_fact(GROUP_CHAT, user_ids=[BOB])
    assert [m.importance for m in grammory.get_all(BOB)] == [1]

    kobold.facts = {BOB: [Fact("bob is a nurse", 3)]}  # known already, but it matters more than it seemed
    grammory.add_user_fact(GROUP_CHAT, user_ids=[BOB])
    assert [m.importance for m in grammory.get_all(BOB)] == [3]

    kobold.facts = {BOB: [Fact("bob is a head nurse", 2)]}
    kobold.decisions = [Decision("UPDATE", 0, "bob is a head nurse")]
    grammory.add_user_fact(GROUP_CHAT, user_ids=[BOB])
    assert [(m.memory, m.importance) for m in grammory.get_all(BOB)] == [("bob is a head nurse", 3)]

    collection.add(ids=["old"], documents=["stored before ratings"], metadatas=[{"user_id": ALICE}])
    assert [m.importance for m in grammory.get_all(ALICE)] == [2]


def test_what_matters_outlasts_trivia():
    clock = Clock(0)
    grammory, _ = new_grammory(FakeKobold(), clock=clock)
    for text, importance in (("trivia", 1), ("ordinary", 2), ("matters", 3)):
        grammory._insert(BOB, text, "", importance)
    left = lambda: sorted(m.memory for m in grammory.get_all(BOB))

    # with ordinary facts lasting 100, trivia lasts 50 and what matters 200
    clock.t = 60
    assert grammory.delete_idle(before=60 - 100) == 1
    assert left() == ["matters", "ordinary"]
    clock.t = 150
    assert grammory.delete_idle(before=150 - 100) == 1
    assert left() == ["matters"]
    clock.t = 201
    assert grammory.delete_idle(before=201 - 100) == 1

    clock.t = 1000
    grammory._insert(BOB, "matters", "", 3)
    clock.t = 1060
    grammory._insert(BOB, "trivia", "", 1)
    clock.t = 1100
    assert grammory.prune(BOB, 1) == 1
    assert left() == ["matters"]  # recalled 100 ago but counted as 50, against trivia's 40 as 80


def test_delete_idle():
    clock = Clock(100)
    grammory, _ = new_grammory(FakeKobold(), clock=clock)
    stale, recalled = seed(grammory, BOB, "stale", "recalled")
    [alices] = seed(grammory, ALICE, "alice stale")
    clock.t = 500
    grammory.mark_recalled([recalled])
    [fresh] = seed(grammory, BOB, "fresh")

    assert grammory.delete_idle(before=400) == 2
    assert sorted(m.memory for m in grammory.get_all(BOB)) == ["fresh", "recalled"]
    assert grammory.get_all(ALICE) == []
    assert grammory.delete_idle(before=400) == 0


def test_search():
    grammory, _ = new_grammory(FakeKobold())
    seed(grammory, BOB, "bob is vegetarian and allergic to nuts", "bob plays guitar")
    seed(grammory, ALICE, "alice is allergic to fruit")

    result = grammory.search("What are bob's dietary restrictions?", filters={"user_id": BOB})

    assert len(result.results) == 2
    assert result.results[0].user_id == BOB
    assert result.results[0].memory == "bob is vegetarian and allergic to nuts"
    assert isinstance(result.results[0].distance, float)


def test_old_string_timestamps_read_as_zero():
    grammory, collection = new_grammory(FakeKobold())
    collection.add(ids=["old"], documents=["bob is old"],
                   metadatas=[{"user_id": BOB, "created_at": "2025-09-03 11:01:00"}])

    [memory] = grammory.get_all(BOB)
    assert (memory.created_at, memory.updated_at, memory.last_recalled_at, memory.source) == (0, 0, 0, "")


# --- impressions ---

BOBS = [Message(BOB, "bob", "woof")]


def test_impression_is_apart_from_the_facts():
    clock = Clock(10)
    kobold = FakeKobold({BOB: ["bob is a nurse who likes dogs"]}, description="bob is a nurse who likes dogs.")
    grammory, collection = new_grammory(kobold, clock=clock)
    grammory._insert(BOB, "trivia", "", 1)
    grammory._insert(BOB, "matters", "", 3)
    seed(grammory, ALICE, "alice's")
    assert grammory.impression(BOB) is None

    made = grammory.update_impression(BOBS, BOB)

    assert kobold.described == [(BOBS, ["matters", "trivia"], None)]
    assert (made.memory, made.user_id, made.importance) == ("bob is a nurse who likes dogs.", BOB, 3)
    assert grammory.impression(BOB) == made
    assert len(grammory.get_all(BOB)) == 2
    assert len(grammory.search("nurse dogs", filters={"user_id": BOB}, n_results=9).results) == 2
    assert len(grammory.search("nurse dogs", n_results=9).results) == 3
    assert grammory.prune(BOB, 0) == 2
    # nor is a fact taken for a repeat of it
    [change] = grammory.add_user_fact(BOBS, user_ids=[BOB])
    assert change.action == "ADD"


def test_impression_builds_on_the_last_one():
    clock = Clock(10)
    kobold = FakeKobold(description="bob is quiet.")
    grammory, _ = new_grammory(kobold, clock=clock)
    grammory.update_impression(BOBS, BOB)
    clock.t = 20
    kobold.description = "bob is loud."

    made = grammory.update_impression(BOBS * 100, BOB)

    assert kobold.described[1][2] == "bob is quiet."
    assert len(kobold.described[1][0]) == 60
    assert (made.memory, made.created_at, made.updated_at) == ("bob is loud.", 10, 20)

    kobold.description = ""  # nothing usable: the last one stays
    assert grammory.update_impression(BOBS, BOB) == made
    assert grammory.update_impression([], BOB) is None


def test_forgetting_an_impression():
    grammory, collection = new_grammory(FakeKobold(description="bob is quiet."))
    seed(grammory, BOB, "a")
    grammory.update_impression(BOBS, BOB)
    grammory.drop_impression(BOB)
    grammory.drop_impression(BOB)
    assert grammory.impression(BOB) is None

    grammory.update_impression(BOBS, BOB)
    assert grammory.delete_all(BOB) == 2
    assert collection.count() == 0


# --- hearsay ---

CARL = "3"


def hear(grammory, text, told_by=ALICE, decision=None):
    grammory.kobold_client.decisions = [decision] if decision else []
    return grammory.add_hearsay(BOB, Fact(text), told_by, source="discord")


def say(grammory, text, decision=None):
    grammory.kobold_client.facts = {BOB: [text]}
    grammory.kobold_client.decisions = [decision] if decision else []
    [change] = grammory.add_user_fact(BOBS, user_ids=[BOB])
    return change


def known(grammory):
    return [(m.memory, m.told_by) for m in grammory.get_all(BOB)]


@pytest.mark.parametrize("decision", [Decision("UPDATE", 0, "bob lives in Texas"), Decision("DELETE", 0)])
def test_hearsay_never_changes_what_the_person_said(decision):
    grammory, _ = new_grammory(FakeKobold())
    say(grammory, "bob lives in Ohio")

    assert hear(grammory, "bob lives in Ohio").action == "NOOP"
    assert known(grammory) == [("bob lives in Ohio", [])]
    assert hear(grammory, "bob moved to Texas", decision=decision).action == "ADD"
    assert known(grammory) == [("bob lives in Ohio", []), ("bob moved to Texas", [ALICE])]


def test_hearsay_changes_other_hearsay():
    grammory, _ = new_grammory(FakeKobold())
    hear(grammory, "bob is moving")
    hear(grammory, "bob is moving", told_by=CARL)
    assert known(grammory) == [("bob is moving", [ALICE, CARL])]

    hear(grammory, "bob moved", told_by=CARL, decision=Decision("UPDATE", 0, "bob moved to Texas"))
    assert known(grammory) == [("bob moved to Texas", [CARL])]
    assert hear(grammory, "bob didn't move", decision=Decision("DELETE", 0)).action == "UPDATE"
    assert known(grammory) == [("bob didn't move", [ALICE])]


def test_saying_it_themselves_makes_it_their_own():
    grammory, _ = new_grammory(FakeKobold())
    hear(grammory, "bob got a job")
    assert say(grammory, "bob got a job").action == "NOOP"
    assert known(grammory) == [("bob got a job", [])]

    hear(grammory, "bob has a dog", decision=Decision("ADD"))
    say(grammory, "bob has two dogs", Decision("UPDATE", 0, "bob has two dogs"))
    assert ("bob has two dogs", []) in known(grammory)


def test_forget_teller():
    grammory, _ = new_grammory(FakeKobold(description="bob is bob."))
    say(grammory, "bob lives in Ohio")
    hear(grammory, "bob got a job", decision=Decision("ADD"))
    hear(grammory, "bob has a dog", decision=Decision("ADD"))
    hear(grammory, "bob has a dog", told_by=CARL)

    # impressions leave hearsay out, so they don't have to be forgotten with it
    grammory.update_impression(BOBS, BOB)
    assert grammory.kobold_client.described[0][1] == ["bob lives in Ohio"]

    assert grammory.forget_teller(ALICE) == 1
    assert known(grammory) == [("bob lives in Ohio", []), ("bob has a dog", [CARL])]


def test_forget_teller_forgets_what_they_told_before_it_changed():
    grammory, _ = new_grammory(FakeKobold())
    hear(grammory, "bob lives in Texas")
    say(grammory, "bob lives in Ohio", Decision("UPDATE", 0, "bob lives in Ohio"))
    previous = lambda: [(m.memory, m.previous) for m in grammory.get_all(BOB)]
    assert previous() == [("bob lives in Ohio", "bob lives in Texas")]

    grammory.forget_teller(CARL)
    assert previous() == [("bob lives in Ohio", "bob lives in Texas")]
    assert grammory.forget_teller(ALICE) == 0
    assert previous() == [("bob lives in Ohio", "")]
