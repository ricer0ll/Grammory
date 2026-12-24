"""Turns "tomorrow" into a date before the model reads it, since a small model leaves it as it is or
gets the date wrong."""

import re
from datetime import date, datetime, timedelta

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_DAYS = {
    "day after tomorrow": 2, "day before yesterday": -2,
    "tomorrow": 1, "tmrw": 1, "tmr": 1, "tmrow": 1, "tomorow": 1, "tommorow": 1, "tommorrow": 1,
    "yesterday": -1, "today": 0,
}
_NAMED = re.compile(rf"\b(?:the )?({'|'.join(_DAYS)})\b", re.IGNORECASE)
_NIGHT = re.compile(r"\b(tonight|last night)\b", re.IGNORECASE)
_COUNTED = re.compile(r"\b(?:in (\d{1,3}) days?|(\d{1,3}) days? ago)\b", re.IGNORECASE)
# Not "next friday", which people mean differently, nor names like Black Friday
_WEEKDAY = re.compile(
    rf"(?<!next )(?<!last )(?<!black )(?<!good )\b(?:this )?({'|'.join(_WEEKDAYS)})\b(?! the 13th)(?! night funkin)",
    re.IGNORECASE,
)
# A message where a weekday may be one that repeats, or one that has been
_NOT_UPCOMING = re.compile(
    r"\b(every|each|weekly|always|usually|from now on|was|were|did|had|went|got|since|ago)\b", re.IGNORECASE
)


def format_date(day: date) -> str:
    return f"{day:%A, %B} {day.day}, {day.year}"


def starting_date(text: str) -> date | None:
    """The date in "On <date>: ...", which is how episodes are written"""
    match = re.match(r"On (\w+, \w+ \d+, \d+): ", text)
    try:
        return datetime.strptime(match[1], "%A, %B %d, %Y").date() if match else None
    except ValueError:
        return None


def resolve_dates(text: str, sent_on: date) -> str:
    """text with the days it names relative to sent_on, when it was sent, written as dates. A weekday
    is the next one there is, and is left alone if it's today's or may not be an upcoming one."""

    def on(days: int) -> str:
        return format_date(sent_on + timedelta(days=days))

    def weekday(match: re.Match) -> str:
        ahead = (_WEEKDAYS.index(match[1].lower()) - sent_on.weekday()) % 7
        return on(ahead) if ahead else match[0]

    # weekdays first: the dates written after have weekdays in them
    if not _NOT_UPCOMING.search(text):
        text = _WEEKDAY.sub(weekday, text)
    text = _NAMED.sub(lambda m: on(_DAYS[m[1].lower()]), text)
    text = _NIGHT.sub(lambda m: f"the night of {on(0 if m[1].lower() == 'tonight' else -1)}", text)
    return _COUNTED.sub(lambda m: on(int(m[1])) if m[1] else on(-int(m[2])), text)
