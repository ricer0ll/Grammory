from datetime import date

import pytest

from grammory.dates import resolve_dates

SUNDAY = date(2026, 12, 20)


@pytest.mark.parametrize("text, want", [
    ("group build is Tomorrow at 8pm", "group build is Monday, December 21, 2026 at 8pm"),
    ("tmrw?", "Monday, December 21, 2026?"),
    ("the day after tomorrow", "Tuesday, December 22, 2026"),
    ("it was yesterday", "it was Saturday, December 19, 2026"),
    ("movie tonight", "movie the night of Sunday, December 20, 2026"),
    ("in 12 days", "Friday, January 1, 2027"),
    ("3 days ago", "Thursday, December 17, 2026"),
    ("contest on saturday", "contest on Saturday, December 26, 2026"),
    ("this friday or tomorrow", "Friday, December 25, 2026 or Monday, December 21, 2026"),
])
def test_resolves(text, want):
    assert resolve_dates(text, SUNDAY) == want


@pytest.mark.parametrize("text", [
    "movie night every friday", "we do it friday from now on", "I love mondays", "next friday", "last friday",
    "we went on saturday", "black friday sale", "it's sunday", "base is at 300, -1200", "next week",
])
def test_leaves_alone(text):
    assert resolve_dates(text, SUNDAY) == text
