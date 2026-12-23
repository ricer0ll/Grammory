import pytest

from grammory.grounding import only_from_bot


@pytest.mark.parametrize("fact, people, bot, want", [
    ("The stronghold is at 1000, 2000, under the village", ["where's the stronghold", "lol ok"], "it's at 1000, 2000, under the village", True),
    ("Minecraft 26.4 adds cheese golems", ["what's new in 26.4", "omg"], "cheese golems", True),
    ("The stronghold is at -640, 880", ["no the stronghold is at -640, 880"], "the stronghold is at 1000, 2000", False),
    # said by a person too, in another form
    ("Villagers restock twice a day", ["a villager can restock twice a day"], "villagers restocks twice a day", False),
    # words the model adds itself, and names
    ("bob's Minecraft server moves on Friday", ["we move the day after tomorrow"], "bob minecraft server friday", False),
    ("The base is in the mesa", ["base is in the mesa"], "", False),
])
def test_only_from_bot(fact, people, bot, want):
    assert only_from_bot(fact, people, [bot], ["bob", "Miko"]) is want
