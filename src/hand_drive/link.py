"""Local TCP link. The ROS side requests one fresh sample at a time."""

import math
import socket
import struct

from .control import Motion


HOST = "127.0.0.1"
PORT = 10680
POLL = b"H"
PACKET = struct.Struct("!Bff")
REPLY_TIMEOUT = 0.25


class MotionReceiver:
    """Receive webcam requests without blocking the ROS timer."""

    def __init__(self, port):
        self.listener = socket.create_server((HOST, port), backlog=1)
        self.listener.setblocking(False)
        self.client = None
        self.sample = None
        self.requested_at = None
        self.buffer = bytearray()

    def disconnect(self):
        if self.client is not None:
            self.client.close()
        self.client = None
        self.sample = None
        self.requested_at = None
        self.buffer.clear()

    def close(self):
        self.disconnect()
        self.listener.close()

    def read(self, now):
        if self.client is None:
            try:
                self.client, _ = self.listener.accept()
            except BlockingIOError:
                return None
            self.client.setblocking(False)

        try:
            if self.requested_at is None:
                self.client.sendall(POLL)
                self.requested_at = now
            if now - self.requested_at >= REPLY_TIMEOUT:
                self.disconnect()
                return None
            data = self.client.recv(PACKET.size - len(self.buffer))
            if not data:
                self.disconnect()
                return None
            self.buffer.extend(data)
        except BlockingIOError:
            return self.sample
        except OSError:
            self.disconnect()
            return None

        if len(self.buffer) == PACKET.size:
            released, forward, turn = PACKET.unpack(self.buffer)
            if not (released in (0, 1) and math.isfinite(forward) and math.isfinite(turn)
                    and abs(forward) <= 1 and abs(turn) <= 1
                    and not (forward and turn) and not (released and (forward or turn))):
                self.disconnect()
                return None
            self.sample = Motion(forward, turn, bool(released))
            self.buffer.clear()
            self.requested_at = None
        return self.sample


def reply(client, motion):
    """Respond to a pending poll with the current frame's request."""
    try:
        token = client.recv(1)
    except BlockingIOError:
        return
    if token != POLL:
        raise ConnectionError("The ROS bridge disconnected or sent an invalid poll")
    client.sendall(PACKET.pack(motion.released, motion.forward, motion.turn))
