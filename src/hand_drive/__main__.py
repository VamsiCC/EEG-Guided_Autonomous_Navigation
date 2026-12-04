"""Preview hand steering from a webcam, or connect it to the local ROS bridge."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import socket
import time

from .control import MAX_ANGULAR, MAX_FRAME_AGE, MAX_LINEAR, STOP, PinchControl, observe_hand
from .link import HOST, PORT, reply


def run_camera(args):
    import cv2
    import mediapipe as mp

    if not args.model.is_file():
        raise ValueError(f"Model file missing: {args.model}. See docs/hand_drive.md.")
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.70,
        min_hand_presence_confidence=0.65,
        min_tracking_confidence=0.65,
    )
    control = PinchControl()
    window = "BrainNav Hand Drive"
    with ExitStack() as stack:
        tracker = stack.enter_context(vision.HandLandmarker.create_from_options(options))
        camera = cv2.VideoCapture(args.camera)
        stack.callback(camera.release)
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open webcam {args.camera}")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        client = None
        cv2.namedWindow(window)
        stack.callback(cv2.destroyAllWindows)
        last_video_ms = -1
        while True:
            frame_time = time.monotonic()
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Webcam stopped delivering frames")
            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            last_video_ms = max(last_video_ms + 1, int(frame_time * 1000))
            hands = tracker.detect_for_video(image, last_video_ms).hand_landmarks
            fresh = time.monotonic() - frame_time < MAX_FRAME_AGE
            hand = observe_hand(hands[0], width / height) if fresh and len(hands) == 1 else None
            motion = control.update(hand, frame_time)
            if hand is not None:
                tips = [(int(hands[0][i].x * width), int(hands[0][i].y * height)) for i in (4, 8)]
                cv2.line(frame, *tips, (110, 230, 255), 3)
            draw_status(cv2, frame, control.state, motion, args.send)
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                control.enabled = not control.enabled
                control.reset()
                motion = STOP
            if args.send:
                if client is None:
                    # Window creation and first inference can exceed the link timeout.
                    # Connect once a frame is ready, starting with a stopped command.
                    client = stack.enter_context(
                        socket.create_connection((HOST, args.port), timeout=2)
                    )
                    client.setblocking(False)
                    control.reset()
                    motion = STOP
                reply(client, motion if time.monotonic() - frame_time < MAX_FRAME_AGE else STOP)


def draw_status(cv2, frame, state, motion, live):
    title = "Robot link | requested motion" if live else "Preview | camera only"
    lines = (
        title,
        state,
        f"Drive {motion.forward * MAX_LINEAR:+.2f} m/s   Turn {motion.turn * MAX_ANGULAR:+.2f} rad/s",
        "Space: enable/disable   Esc: exit",
    )
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 104), (28, 28, 28), -1)
    for index, line in enumerate(lines):
        cv2.putText(frame, line, (12, 22 + 24 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.57, (230, 245, 255), 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--model", type=Path, default=Path("models/hand_drive/hand_landmarker.task"))
    parser.add_argument("--send", action="store_true", help="Link to a running local ROS bridge")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.camera < 0:
        parser.error("Choose a valid TCP port and a nonnegative webcam index")
    try:
        run_camera(args)
    except KeyboardInterrupt:
        pass
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Hand drive: {exc}\n")


if __name__ == "__main__":
    main()
