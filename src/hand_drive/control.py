"""Translate a held pinch into a bounded request for one drive axis."""

from dataclasses import dataclass
import math


MAX_FRAME_AGE = 0.20
PINCH_HOLD = 0.25
CLOSE_RATIO = 0.25
OPEN_RATIO = 0.37
MAX_LINEAR = 0.12  # m/s
MAX_ANGULAR = 0.65  # rad/s


@dataclass(frozen=True)
class Hand:
    x: float
    scale: float
    pinch_ratio: float


@dataclass(frozen=True)
class Motion:
    forward: float = 0.0  # in [-1, 1], before the ROS speed limit
    turn: float = 0.0
    released: bool = False


STOP = Motion()


def observe_hand(landmarks, aspect):
    """Measure the pinch and palm in image-width units."""
    wrist, thumb, index, first, middle, last = (
        landmarks[i] for i in (0, 4, 8, 5, 9, 17)
    )
    if any(not (0 <= p.x <= 1 and 0 <= p.y <= 1)
           for p in (wrist, thumb, index, first, middle, last)):
        return None

    def distance(a, b):
        return math.hypot(a.x - b.x, (a.y - b.y) / aspect)

    scale = max(distance(wrist, middle), distance(first, last))
    if not 0.055 <= scale <= 0.45:
        return None
    return Hand((thumb.x + index.x) / 2, scale, distance(thumb, index) / scale)


def axis(delta, dead_zone, full_scale):
    strength = min(1.0, max(0.0, (abs(delta) - dead_zone) / (full_scale - dead_zone)))
    return math.copysign(strength, delta) if strength else 0.0


class PinchControl:
    """Arm only after seeing an open hand, and reset the origin at each pinch."""

    def __init__(self):
        self.enabled = False
        self.state = "Disabled"
        self.reset()

    def reset(self):
        self.ready = False
        self.pinch_since = None
        self.origin = None
        self.last_frame = None

    def update(self, hand, now):
        if not self.enabled or hand is None:
            self.reset()
            self.state = "Show one hand" if self.enabled else "Disabled"
            return STOP
        if self.last_frame is not None and now - self.last_frame >= MAX_FRAME_AGE:
            self.reset()
        self.last_frame = now

        if hand.pinch_ratio >= OPEN_RATIO:
            self.ready = True
            self.pinch_since = self.origin = None
            self.state = "Ready to pinch"
            return Motion(released=True)
        if not self.ready:
            self.state = "Open your hand"
            return STOP

        if self.origin is None:
            if hand.pinch_ratio > CLOSE_RATIO:
                self.pinch_since = None
                return STOP
            if self.pinch_since is None:
                self.pinch_since = now
            self.state = "Hold pinch"
            if now - self.pinch_since < PINCH_HOLD:
                return STOP
            self.origin = hand

        self.state = "Pinch held"
        turn = axis(self.origin.x - hand.x, 0.055, 0.22)
        forward = axis(hand.scale / self.origin.scale - 1, 0.15, 0.45)
        return Motion(turn=turn) if abs(turn) > abs(forward) else Motion(forward=forward)
