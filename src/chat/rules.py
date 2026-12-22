"""Answers the app can give *exactly*, from the live numbers, without any AI model.

A question is matched against a short list of patterns (most specific first).  The answer is built from the
:class:`~src.chat.context.ChatContext`, so it never says anything the camera and the session did not show.
:func:`answer` returns ``None`` for a question it does not understand; the caller then tries the local model.

About "looking away": the app judges it from the direction of the head, not from the eyes, so the wording says
"your head is turned away from the screen" and never claims to know where you are looking.
"""

from __future__ import annotations

import re

from src.chat.context import ChatContext
from src.utils.greeting import greeting_word

CAMERA_OFF = "The camera is off, so I cannot see you. Press Start monitoring and ask me again."

CAPABILITIES = (
    "I can tell you how focused you are, what you are holding, how many times you got distracted, "
    "how long your session has lasted, and the time. Try asking: how am I doing, or what am I holding?"
)

NOT_UNDERSTOOD = (
    "I am not sure how to answer that. I can tell you how focused you are, what you are holding, "
    "how many times you got distracted, or the time."
)

_STATE_PHRASES = {
    "FOCUSED": "you are focused",
    "DISTRACTED": "your head is turned away from the screen",
    "DROWSY": "your eyes look drowsy",
    "PHONE DETECTED": "I can see a phone",
    "NO FACE": "I cannot see your face",
}


def normalize(text: str) -> str:
    """Lower case, letters and digits only, single spaces: ``"What's in my hand?"`` -> ``"what s in my hand"``."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def spoken_duration(seconds: float) -> str:
    """``"45 seconds"``, ``"3 minutes and 20 seconds"``, ``"12 minutes"``, ``"1 hour and 5 minutes"``."""
    total = max(0, round(seconds))
    if total < 5:
        return "a few seconds"
    if total < 60:
        return f"{total} seconds"
    minutes, secs = divmod(total, 60)
    if minutes < 10:
        word = f"{minutes} minute{'s' if minutes != 1 else ''}"
        return f"{word} and {secs} seconds" if secs >= 5 else word
    if minutes < 60:
        return f"{minutes} minutes"
    hours, minutes = divmod(minutes, 60)
    word = f"{hours} hour{'s' if hours != 1 else ''}"
    return f"{word} and {minutes} minute{'s' if minutes != 1 else ''}" if minutes else word


def _addressed(ctx: ChatContext, text: str) -> str:
    """``"Abdul, you are focused."`` - the name in front when there is one."""
    name = ctx.user_name.strip()
    return f"{name}, {text}" if name else text[0].upper() + text[1:]


def _names(items: tuple[str, ...]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# --------------------------------------------------------------------------- #
# Answers
# --------------------------------------------------------------------------- #
def _status(ctx: ChatContext) -> str:
    if not ctx.camera_on or ctx.state is None:
        return CAMERA_OFF
    phrase = _STATE_PHRASES.get(ctx.state, ctx.state.lower())
    text = f"{phrase}, and it has lasted {spoken_duration(ctx.state_seconds)}."
    if ctx.session_active and ctx.session_seconds >= 20:
        text += f" Your focus score this session is {round(ctx.focus_percent)} percent."
    return _addressed(ctx, text)


def _holding(ctx: ChatContext) -> str:
    if not ctx.camera_on:
        return CAMERA_OFF
    text = ctx.holding or "I do not see an object in your hand right now."
    if ctx.other_objects:
        text += f" I can also see {_names(ctx.other_objects)}."
    return text


def _see(ctx: ChatContext) -> str:
    if not ctx.camera_on:
        return CAMERA_OFF
    parts = ["I can see your face." if ctx.face_present else "I cannot see your face right now."]
    parts.append(ctx.holding or "I do not see an object in your hand.")
    if ctx.other_objects:
        parts.append(f"I can also see {_names(ctx.other_objects)}.")
    return " ".join(parts)


def _count(ctx: ChatContext) -> str:
    if not ctx.session_active:
        return "There is no session running yet, so I have nothing to count."
    count = ctx.distraction_events
    if count == 0:
        return "You have not lost focus once in this session. Well done."
    text = f"You lost focus {count} time{'s' if count != 1 else ''} in this session"
    breakdown = [f"{n} by {state.lower()}" for state, n in sorted(ctx.events_by_state.items(), key=lambda kv: -kv[1]) if n]
    return text + (": " + ", ".join(breakdown) + "." if breakdown else ".")


def _session(ctx: ChatContext) -> str:
    if not ctx.session_active:
        return "There is no session running. Start monitoring and I will keep track."
    return (
        f"This session has lasted {spoken_duration(ctx.session_seconds)}. "
        f"You were focused for {spoken_duration(ctx.focused_seconds)}, which is {round(ctx.focus_percent)} percent."
    )


def _time(ctx: ChatContext) -> str:
    return f"It is {ctx.now:%I:%M %p}".replace("It is 0", "It is ") + "."


def _date(ctx: ChatContext) -> str:
    return f"Today is {ctx.now:%A}, {ctx.now.day} {ctx.now:%B %Y}."


def _who(ctx: ChatContext) -> str:
    return (
        "I am your Smart Desk Focus Assistant. I watch your focus through the camera, name what you hold, "
        "and I run entirely on this computer."
    )


def _my_name(ctx: ChatContext) -> str:
    name = ctx.user_name.strip()
    return f"You are {name}." if name else "I do not know your name yet. You can set it in Settings."


def _greeting(ctx: ChatContext) -> str:
    name = ctx.user_name.strip()
    hello = greeting_word(ctx.now.hour)
    return f"{hello}, {name}. How can I help?" if name else f"{hello}. How can I help?"


def _thanks(ctx: ChatContext) -> str:
    name = ctx.user_name.strip()
    return f"You are welcome, {name}." if name else "You are welcome."


def _goodbye(ctx: ChatContext) -> str:
    name = ctx.user_name.strip()
    return f"Goodbye{', ' + name if name else ''}. Keep up the good work."


def _help(ctx: ChatContext) -> str:
    return CAPABILITIES


# --------------------------------------------------------------------------- #
# Matching (most specific first)
# --------------------------------------------------------------------------- #
_GREETING_ONLY = re.compile(r"^(hello|hi|hey|hallo|good morning|good afternoon|good evening|good day)( there| assistant)?$")

_RULES = (
    (re.compile(r"\b(thank you|thanks|thank u|cheers)\b"), _thanks),
    (re.compile(r"\b(goodbye|bye|see you|good night)\b"), _goodbye),
    (re.compile(r"\b(what time|the time|time is it|current time)\b"), _time),
    (re.compile(r"\b(what day|the date|todays date|today s date|what is today|which day)\b"), _date),
    (re.compile(r"\b(who are you|what are you|your name|introduce yourself)\b"), _who),
    (re.compile(r"\b(my name|who am i)\b"), _my_name),
    (re.compile(r"\b(what can you do|what can i ask|can you help|help me with|how do you work|your commands|what do you do)\b|^help$"), _help),
    (re.compile(r"\b(how many times|how many distractions|number of (times|distractions)|how often|count)\b.*"), _count),
    (re.compile(r"\b(how long|how much time|session|working for|been working|duration)\b"), _session),
    (re.compile(r"\b(what do you see|what can you see|what are you seeing|do you see|can you see)\b"), _see),
    (re.compile(r"\b(holding|hold|in my hand|my hand|what is this|what is it|what s this|which object)\b"), _holding),
    (
        re.compile(
            r"\b(how am i doing|how am i|am i (focused|focusing|distracted|drowsy|sleepy|paying attention|on task|doing)|"
            r"my (status|state|focus)|focus score|how focused|how is my focus|how s my focus|focus level)\b"
        ),
        _status,
    ),
)


def answer(utterance: str, ctx: ChatContext) -> str | None:
    """The exact answer to ``utterance``, or ``None`` when the app cannot answer it from its own numbers."""
    text = normalize(utterance)
    if not text:
        return None
    if _GREETING_ONLY.match(text):
        return _greeting(ctx)
    for pattern, handler in _RULES:
        if pattern.search(text):
            return handler(ctx)
    return None
