"""What the voice assistant says about the recognised object, and when.

The decision logic is pure (it takes the current time as an argument and never speaks), so
the cooldown rules can be tested exactly.  Speaking itself is done by
``VoiceAlertManager.say`` on the existing speech thread.

Two-step protocol, so an announcement is never "used up" without being heard::

    announcement = announcer.propose(recognition, now)     # decide, change nothing
    if announcement and voice.say(announcement.text):      # the speech thread was free
        announcer.commit(announcement, now)                # only now start the cooldown

Rules
-----
* **Once per appearance.**  An object that stays in view is announced once, not every frame.
  (``repeat_after_seconds > 0`` makes it repeat at that interval.)
* **Cooldown.**  The *same sentence* is not repeated within ``cooldown_seconds``.  If the
  object leaves and comes back sooner, the announcement simply waits until the cooldown ends.
* **Change.**  A different object, or stronger evidence about the same one (near -> held),
  is announced straight away (after the short ``min_gap_seconds`` between any two sentences).
* **No chatter on downgrades.**  "Held" slipping to "near" for the same object is silent.
* **Honest wording.**  "You are holding ..." is only used for the ``HELD`` association *and* a
  confident name.  A shakier name is "this appears to be ...", and an object the models could not
  name is "I can see an object in your hand, but I cannot identify it confidently."  The app never
  invents a name.
* **Personal.**  Every sentence starts with the configured name ("Abdul Sattar, you are holding a
  book."), and the first one of a session with "Hello <name>,".
"""

from __future__ import annotations

from dataclasses import dataclass

from src.core.recognition import RecognitionStatus, RecognizedObject
from src.detection.hand_object import Association, rank
from src.detection.object_catalog import with_article
from src.utils.config import AssistantConfig
from src.utils.greeting import greeting_word

UNKNOWN_IN_HAND = "I can see an object in your hand, but I cannot identify it confidently."
UNKNOWN_NEAR_HAND = "I can see an object near your hand, but I cannot identify it confidently."
UNKNOWN_ALONE = "I can see an object, but I cannot identify it confidently."


def _body(obj: RecognizedObject) -> str:
    """The sentence about ``obj`` without the name prefix, starting with a capital letter."""
    if obj.is_unknown:
        if obj.association is Association.HELD:
            return UNKNOWN_IN_HAND
        return UNKNOWN_NEAR_HAND if obj.association is Association.NEAR else UNKNOWN_ALONE
    thing = with_article(obj.spoken_name)
    if obj.association is Association.HELD:
        return f"This appears to be {thing}." if obj.uncertain else f"You are holding {thing}."
    if obj.association is Association.NEAR:
        return f"I think I see {thing} near your hand." if obj.uncertain else f"I detected {thing} near your hand."
    return f"I think I see {thing}." if obj.uncertain else f"I detected {thing}."


def sentence_for(obj: RecognizedObject, name: str = "", *, greeting: bool = False) -> str:
    """The sentence that describes ``obj`` truthfully, addressed to ``name`` (if given).

    Args:
        obj: The recognised object.
        name: Who to address ("Abdul Sattar"); empty means no name.
        greeting: Start with "Hello <name>," (used for the first announcement of a session).
    """
    body = _body(obj)
    name = name.strip()
    if not name:
        return body
    lead = f"Hello {name}, " if greeting else f"{name}, "
    first_word = body.split(" ", 1)[0]
    if first_word != "I":  # "I" is always a capital letter; "This" / "You" continue the sentence in lower case
        body = body[0].lower() + body[1:]
    return lead + body


def voice_test_sentence(name: str = "") -> str:
    """What the "Test voice" button says: short, and shows the name and speaking style in use."""
    name = name.strip()
    greeting = f"Hello {name}, this is" if name else "This is"
    return f"{greeting} a voice test. I will tell you what you hold, like this: you are holding a book."


def welcome_sentence(name: str = "", hour: int = 12, *, names_objects: bool = True) -> str:
    """What is said when monitoring starts: a time-of-day greeting with the name, then a short invitation.

    Args:
        name: Who to address ("Abdul Sattar"); empty means no name.
        hour: The local hour (0-23), which decides "Good morning" / "Good afternoon" / "Good evening".
        names_objects: Whether objects will be named.  The last sentence is only said when that is true, so the
            welcome never promises something the app will not do.
    """
    name = name.strip()
    greeting = f"{greeting_word(hour)}, {name}." if name else f"{greeting_word(hour)}."
    sentence = f"{greeting} Welcome. Are you ready to focus?"
    if names_objects:
        sentence += " Hold something in your hand and I will tell you what it is."
    return sentence


def _level(obj: RecognizedObject) -> int:
    """How strong the evidence is: the association first, then a sure name beats an uncertain one."""
    return rank(obj.association) * 2 + (0 if obj.uncertain else 1)


@dataclass(frozen=True)
class Announcement:
    """A sentence the announcer wants spoken."""

    text: str
    label: str
    association: Association
    uncertain: bool = False
    confidence: float = 0.0
    level: int = 0

    @property
    def key(self) -> str:
        """Identity used for the cooldown: the same object with the same strength of evidence."""
        return f"{self.label}|{self.association.value}|{'u' if self.uncertain else 'c'}"


@dataclass(frozen=True)
class AnnouncementRecord:
    """The most recent sentence that was actually queued for speech (shown in the dashboard)."""

    text: str
    label: str
    association: Association
    at: float
    uncertain: bool = False
    confidence: float = 0.0


@dataclass
class _Current:
    label: str
    level: int
    at: float


class ObjectAnnouncer:
    """Decides when a recognised object is worth a spoken sentence.

    Args:
        config: Voice on/off, cooldown, minimum gap and repeat interval.
    """

    def __init__(self, config: AssistantConfig) -> None:
        self._config = config
        self._current: _Current | None = None
        self._last_any: float | None = None
        self._last_by_key: dict[str, float] = {}
        self._last_record: AnnouncementRecord | None = None
        self._greeted = False

    @property
    def last_record(self) -> AnnouncementRecord | None:
        """The most recent announcement that was queued, or ``None``."""
        return self._last_record

    def mark_greeted(self) -> None:
        """The user was already welcomed this session, so the first object sentence skips "Hello <name>,"."""
        self._greeted = True

    def update_config(self, config: AssistantConfig) -> None:
        """Apply new settings without forgetting what was announced."""
        self._config = config

    def reset(self) -> None:
        """Forget everything (new session)."""
        self._current = None
        self._last_any = None
        self._last_by_key.clear()
        self._last_record = None
        self._greeted = False

    # ------------------------------------------------------------------ #
    def propose(self, recognition: RecognitionStatus, now: float) -> Announcement | None:
        """Decide whether to say something now.  Changes no state."""
        cfg = self._config
        primary = recognition.primary if recognition.objects_enabled else None
        if primary is None:
            self._current = None  # it has left: the next appearance may be announced again
            return None
        if not cfg.voice_enabled:
            return None  # nothing is marked as announced, so switching voice on announces what is in view
        if primary.is_unknown and not cfg.announce_unknown:
            return None

        current = self._current
        if current is not None and current.label == primary.label:
            stronger = _level(primary) > current.level
            due_again = cfg.repeat_after_seconds > 0 and now - current.at >= cfg.repeat_after_seconds
            if not stronger and not due_again:
                return None  # same object, same or weaker evidence: already said

        greeting = cfg.greet_first and not self._greeted
        announcement = Announcement(
            sentence_for(primary, cfg.user_name, greeting=greeting),
            primary.label,
            primary.association,
            uncertain=primary.uncertain,
            confidence=primary.confidence,
            level=_level(primary),
        )
        if self._last_any is not None and now - self._last_any < cfg.min_gap_seconds:
            return None
        last_same = self._last_by_key.get(announcement.key)
        if last_same is not None and now - last_same < cfg.cooldown_seconds:
            return None
        return announcement

    def commit(self, announcement: Announcement, now: float) -> None:
        """Record that ``announcement`` was queued for speech at ``now``."""
        level = announcement.level
        if self._current is not None and self._current.label == announcement.label:
            level = max(level, self._current.level)  # a later "near" must not forget an earlier "held"
        self._current = _Current(announcement.label, level, now)
        self._last_any = now
        self._last_by_key[announcement.key] = now
        self._greeted = True
        self._last_record = AnnouncementRecord(
            announcement.text,
            announcement.label,
            announcement.association,
            now,
            announcement.uncertain,
            announcement.confidence,
        )
