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
* **Honest wording.**  "You are holding ..." is only used for the ``HELD`` association;
  otherwise the sentence only says what was *detected*.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.core.recognition import RecognitionStatus, RecognizedObject
from src.detection.hand_object import Association, rank
from src.detection.object_catalog import with_article
from src.utils.config import AssistantConfig

UNKNOWN_SENTENCE = "Unknown object detected."


def sentence_for(obj: RecognizedObject) -> str:
    """The sentence that describes ``obj`` truthfully."""
    if obj.is_unknown:
        return UNKNOWN_SENTENCE
    thing = with_article(obj.spoken_name)
    if obj.association is Association.HELD:
        return f"You are holding {thing}."
    if obj.association is Association.NEAR:
        return f"I detected {thing} near your hand."
    return f"I detected {thing}."


@dataclass(frozen=True)
class Announcement:
    """A sentence the announcer wants spoken."""

    text: str
    label: str
    association: Association

    @property
    def key(self) -> str:
        """Identity used for the cooldown: the same object with the same strength of evidence."""
        return f"{self.label}|{self.association.value}"


@dataclass(frozen=True)
class AnnouncementRecord:
    """The most recent sentence that was actually queued for speech (shown in the dashboard)."""

    text: str
    label: str
    association: Association
    at: float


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

    @property
    def last_record(self) -> AnnouncementRecord | None:
        """The most recent announcement that was queued, or ``None``."""
        return self._last_record

    def update_config(self, config: AssistantConfig) -> None:
        """Apply new settings without forgetting what was announced."""
        self._config = config

    def reset(self) -> None:
        """Forget everything (new session)."""
        self._current = None
        self._last_any = None
        self._last_by_key.clear()
        self._last_record = None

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
            stronger = rank(primary.association) > current.level
            due_again = cfg.repeat_after_seconds > 0 and now - current.at >= cfg.repeat_after_seconds
            if not stronger and not due_again:
                return None  # same object, same or weaker evidence: already said

        announcement = Announcement(sentence_for(primary), primary.label, primary.association)
        if self._last_any is not None and now - self._last_any < cfg.min_gap_seconds:
            return None
        last_same = self._last_by_key.get(announcement.key)
        if last_same is not None and now - last_same < cfg.cooldown_seconds:
            return None
        return announcement

    def commit(self, announcement: Announcement, now: float) -> None:
        """Record that ``announcement`` was queued for speech at ``now``."""
        level = rank(announcement.association)
        if self._current is not None and self._current.label == announcement.label:
            level = max(level, self._current.level)  # a later "near" must not forget an earlier "held"
        self._current = _Current(announcement.label, level, now)
        self._last_any = now
        self._last_by_key[announcement.key] = now
        self._last_record = AnnouncementRecord(announcement.text, announcement.label, announcement.association, now)
