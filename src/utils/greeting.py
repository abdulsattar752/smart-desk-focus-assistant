"""The time-of-day greeting word, shared by the dashboard header and the spoken welcome."""

from __future__ import annotations

HELLO = "Hello"


def greeting_word(hour: int) -> str:
    """``Good morning`` / ``Good afternoon`` / ``Good evening`` by the local hour; a plain ``Hello`` at night.

    05:00-11:59 morning, 12:00-16:59 afternoon, 17:00-21:59 evening.  From 22:00 to 04:59 both "Good evening"
    and "Good morning" would be wrong, so it is just "Hello".
    """
    if 5 <= hour < 12:
        return "Good morning"
    if 12 <= hour < 17:
        return "Good afternoon"
    if 17 <= hour < 22:
        return "Good evening"
    return HELLO
