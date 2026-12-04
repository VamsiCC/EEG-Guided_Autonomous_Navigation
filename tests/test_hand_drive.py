"""Regression checks for the hand-drive release, transport and lidar gates."""

import math
import socket
from types import SimpleNamespace

import pytest

from src.hand_drive.control import Hand, Motion, PinchControl, STOP
from src.hand_drive.link import HOST, PACKET, POLL, REPLY_TIMEOUT, MotionReceiver, reply
from src.hand_drive.ros_bridge import sector_clear


OPEN = Hand(0.5, 0.15, 0.6)
PINCH = Hand(0.5, 0.15, 0.15)


def engage(control, time):
    assert control.update(OPEN, time).released
    for offset in (0.05, 0.15, 0.25, 0.35):
        assert control.update(PINCH, time + offset) == STOP


def test_pinch_requires_release_and_a_deliberate_hold():
    control = PinchControl()
    assert control.update(OPEN, 0) == STOP
    control.enabled = True
    assert control.update(PINCH, 0.05) == STOP
    assert control.update(Hand(0.2, 0.15, 0.15), 0.15) == STOP
    engage(control, 0.2)
    assert control.update(Hand(0.2, 0.15, 0.15), 0.60) == Motion(turn=1.0)
    assert control.update(Hand(0.8, 0.15, 0.15), 0.65) == Motion(turn=-1.0)
    assert control.update(Hand(0.5, 0.22, 0.15), 0.70) == Motion(forward=1.0)
    assert control.update(Hand(0.5, 0.08, 0.15), 0.75) == Motion(forward=-1.0)
    assert control.update(OPEN, 0.80) == Motion(released=True)


@pytest.mark.parametrize("lose_hand", [True, False])
def test_lost_hand_or_frame_gap_requires_release_to_rearm(lose_hand):
    control = PinchControl()
    control.enabled = True
    engage(control, 0)
    moved = Hand(0.25, 0.15, 0.15)
    assert control.update(moved, 0.40).turn == 1
    if lose_hand:
        assert control.update(None, 0.45) == STOP
    assert control.update(moved, 0.70) == STOP
    assert control.update(moved, 0.75) == STOP
    engage(control, 0.80)
    assert control.update(moved, 1.20).turn == 1


def test_local_link_stops_on_silence_and_rejects_invalid_packets():
    receiver = MotionReceiver(0)
    port = receiver.listener.getsockname()[1]
    try:
        with socket.create_connection((HOST, port), timeout=1) as client:
            assert receiver.read(0) is None
            reply(client, Motion(forward=0.5))
            assert receiver.read(0.05) == Motion(forward=0.5)
            assert receiver.read(0.1) == Motion(forward=0.5)
            assert receiver.read(0.1 + REPLY_TIMEOUT + 0.01) is None
        with socket.create_connection((HOST, port), timeout=1) as client:
            assert receiver.read(1) is None
            assert client.recv(1) == POLL
            client.sendall(PACKET.pack(0, math.nan, 0))
            assert receiver.read(1.05) is None
            assert receiver.client is None
    finally:
        receiver.close()


def test_lidar_clearance_includes_reverse_and_turning():
    scan = SimpleNamespace(angle_min=-math.pi, angle_increment=math.tau / 360,
                           range_min=0.12, range_max=3.5, ranges=[math.inf] * 360)
    forward, reverse, turn = Motion(forward=1), Motion(forward=-1), Motion(turn=1)
    assert all(sector_clear(scan, motion) for motion in (forward, reverse, turn))
    scan.ranges[180] = 0.35
    assert not sector_clear(scan, forward)
    assert sector_clear(scan, reverse)
    scan.ranges[0] = 0.20
    assert not sector_clear(scan, reverse)
    assert not sector_clear(scan, turn)
    scan.ranges = [math.nan] * 360
    assert not sector_clear(scan, forward)
    scan.ranges = [math.inf] * 180
    assert not sector_clear(scan, turn)
