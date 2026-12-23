import pytest

from grammory import Decision
from grammory.matching import check_target, related, sounds_like_a_change

BOB = ["bob plays guitar", "bob lives in Texas"]


@pytest.mark.parametrize("decision, fact, stored, want", [
    # the wrong number, put right by what the rewording shares with the facts
    (Decision("UPDATE", 0, "bob lives in Ohio"), "bob moved to Ohio", BOB, Decision("UPDATE", 1, "bob lives in Ohio")),
    (Decision("DELETE", 1), "bob quit playing guitar", BOB, Decision("DELETE", 0)),
    (Decision("NOOP", 1), "bob plays the guitar", BOB, Decision("NOOP", 0)),
    # about none of them: a name they all have doesn't count
    (Decision("UPDATE", 0, "bob has two dogs"), "bob has two dogs", BOB, Decision("ADD")),
    # already known, but not all of it
    (Decision("NOOP", 0), "bob plays guitar in a band", BOB, Decision("ADD")),
    (Decision("ADD"), "bob plays guitar", BOB, Decision("ADD")),
    (Decision("UPDATE", 0, "The base is at 5, 5"), "The base is at 5, 5", ["The base is in the mesa"], Decision("UPDATE", 0, "The base is at 5, 5")),
])
def test_check_target(decision, fact, stored, want):
    assert check_target(decision, fact, stored) == want


def test_related_and_changes():
    assert related("The iron farm moved", ["The gold farm is big", "Movie night is on Friday", "The iron farm is big"]) == [2, 0]
    assert sounds_like_a_change("The base moved") and not sounds_like_a_change("The base is known to all")
