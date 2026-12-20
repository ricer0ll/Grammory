import uuid

import chromadb
import pytest

from grammory import Grammory, KoboldError, Message
from fakekobold import FakeKobold

ALICE, BOB, MIKO = "1", "2", "9"


def new_grammory(kobold, window_size=40) -> tuple[Grammory, chromadb.Collection]:
    collection = chromadb.Client().create_collection(name=f"test_{uuid.uuid4().hex}")
    return Grammory(collection=collection, kobold_client=kobold, window_size=window_size), collection


def stored(collection) -> list[tuple[str, str]]:
    got = collection.get()
    return sorted((m["user_id"], d) for d, m in zip(got["documents"], got["metadatas"]))


GROUP_CHAT = [
    Message(ALICE, "alice", "I'm vegetarian"),
    Message(BOB, "bob", "I play guitar"),
    Message(MIKO, "Miko", "I like cats"),
]


def test_facts_are_stored_against_the_user_they_are_about():
    kobold = FakeKobold({ALICE: ["alice is vegetarian"], BOB: ["bob plays guitar"]})
    grammory, collection = new_grammory(kobold)

    learned = grammory.add_user_fact(GROUP_CHAT, user_ids=[ALICE, BOB])

    assert learned == {ALICE: ["alice is vegetarian"], BOB: ["bob plays guitar"]}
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

    assert grammory.add_user_fact(GROUP_CHAT) == {}
    assert grammory.add_user_fact([]) == {}
    assert stored(collection) == []


def test_kobold_failure_stores_nothing_and_raises():
    grammory, collection = new_grammory(FakeKobold(error=KoboldError("down")))

    with pytest.raises(KoboldError):
        grammory.add_user_fact(GROUP_CHAT)
    assert stored(collection) == []


def test_window_size_must_be_positive():
    with pytest.raises(ValueError):
        new_grammory(FakeKobold(), window_size=0)


def test_search():
    kobold = FakeKobold({BOB: ["bob is vegetarian and allergic to nuts", "bob plays guitar"]})
    grammory, _ = new_grammory(kobold)
    grammory.add_user_fact(GROUP_CHAT)

    result = grammory.search("What are bob's dietary restrictions?", filters={"user_id": BOB})

    assert len(result.results) == 2
    assert result.results[0].user_id == BOB
    assert result.results[0].memory == "bob is vegetarian and allergic to nuts"
    assert isinstance(result.results[0].distance, float)
