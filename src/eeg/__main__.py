"""Run from the repository root: python3 -m src.eeg --help."""

import argparse
import json
import shlex
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np

from .model import MODEL_METHODS, load_model, train_model
from .signal import DecisionGate, LABELS, quality_error, spectral_diagnostics, timing_error
from .stream import EEGStream, EEGTimingError, diagnose_timing, list_streams


IMAGERY_TASKS = {
    "curl": "fingers curl and release",
    "squeeze": "hand squeeze and release an imaginary ball",
    "tap": "fingers tap one at a time",
}


def check(args, stream):
    print(f"Stream: {stream.name}, nominal {stream.fs:g} Hz, channels {stream.channels}")
    for _ in range(args.windows):
        # Diagnostics report suspect timing; collection and prediction retain
        # strict validation and never train or emit a candidate from it.
        x, ts = stream.read_window(args.seconds, strict_timing=False)
        duration = ts[-1] - ts[0]
        rate_text = f"{(len(ts) - 1) / duration:.1f} Hz" if duration > 0 else "undefined rate"
        print(f"Observed {rate_text}; {x.shape}; quality: {quality_error(x, args.max_ptp_uv) or 'basic checks passed'}")
        print(f"  Timing: {timing_error(ts, stream.fs) or 'basic checks passed'}")
        diagnostics = spectral_diagnostics(x, stream.fs) if args.spectral and np.isfinite(x).all() else None
        for index, (ch, values) in enumerate(zip(stream.channels, x)):
            print(f"  CH{ch}: std={values.std():.2f} uV, peak-to-peak={np.ptp(values):.2f} uV")
            if diagnostics is not None:
                d = diagnostics[index]
                peak_text = f"{d['peak_hz']:.1f} Hz" if d["peak_hz"] is not None else "none"
                print(f"    7-30 Hz: std={d['band_7_30_std_uv']:.2f} uV, "
                      f"peak-to-peak={d['band_7_30_ptp_uv']:.2f} uV; strongest peak={peak_text}; "
                      f"50 Hz={100*d['line_50_fraction']:.1f}%, "
                      f"60 Hz={100*d['line_60_fraction']:.1f}%, below 7 Hz={100*d['below_7_fraction']:.1f}%")


def collect(args, stream, display=None):
    if not args.channel_names or len(args.channel_names) != len(stream.channels):
        raise ValueError("Supply --channel-names for every selected channel, in actual electrode wiring order")
    baseline_seconds = getattr(args, "baseline_seconds", 0.0)
    imagery_task = getattr(args, "imagery_task", "curl")
    imagery_instruction = IMAGERY_TASKS[imagery_task]
    if baseline_seconds and (baseline_seconds > args.rest_seconds or round(baseline_seconds * stream.fs) < 32):
        raise ValueError("--baseline-seconds must fit within --rest-seconds and contain at least 32 samples")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Recording folder {output} contains files. Choose a new --output to preserve them.")
    session_id = str(uuid.uuid4())
    rng = np.random.default_rng(args.seed)
    # Each block contains every class once, in a shuffled order.
    schedule = [str(label) for _ in range(args.trials_per_class) for label in rng.permutation(LABELS)]
    print("Keep eyes centered and hands/jaw still. Keep both real hands relaxed.")
    print(f"Imagine the FEELING of the cued hand's movement: {imagery_instruction}.")
    print(f"Declared input filtering: {args.input_filtering}. Keep the GUI settings fixed.")
    if any(name.upper() == f"CH{ch}" for name, ch in zip(args.channel_names, stream.channels)):
        print("CH labels identify wires, not scalp positions. Verify C3/C4 coverage and record your wiring.")
    print("LEFT = left hand; RIGHT = right hand; REST = relax without imagery.")
    if baseline_seconds:
        print(f"Saving {baseline_seconds:g}s of pre-cue rest per trial for baseline diagnostics.")
    if display is not None:
        display.ready(stream)
        display.show("GET READY", "Relax both hands. Starting in three seconds.")
    print("Starting in 3 seconds. Ctrl+C preserves completed trials.")
    stream.wait(3)
    rejected_attempts = 0
    for index, label in enumerate(schedule):
        for attempt in range(1, 4):
            progress = f"Trial {index + 1} of {len(schedule)}"
            print(f"\n{index + 1}/{len(schedule)}: RELAX for {args.rest_seconds:g}s (attempt {attempt}/3)", flush=True)
            if display is not None:
                display.show("RELAX", "Relax both hands. Keep your gaze centered.", progress)
            try:
                baseline = {}
                if baseline_seconds:
                    if args.rest_seconds > baseline_seconds:
                        stream.wait(args.rest_seconds - baseline_seconds)
                    bx, bts = stream.read_window(baseline_seconds)
                    # Let an allowed, slightly future-dated LSL sample elapse
                    # before showing the cue; keep draining the inlet meanwhile.
                    ahead = bts[-1] - stream.lsl.local_clock()
                    if ahead >= 0:
                        stream.wait(ahead + 1 / stream.fs)
                    if bts[-1] >= stream.lsl.local_clock():
                        raise EEGTimingError("Pre-cue baseline timestamps extend beyond cue presentation time")
                    baseline = dict(baseline_samples_uv=bx, baseline_timestamps=bts,
                                    baseline_seconds_requested=baseline_seconds,
                                    baseline_quality_error=quality_error(bx, args.max_ptp_uv) or "")
                else:
                    stream.wait(args.rest_seconds)
                instruction = ("Relax both hands; no imagery." if label == "rest" else
                               f"FEEL your {label.upper()} {imagery_instruction}; keep the hand still.")
                print(f"TASK: {label.upper()} - {instruction} Keep this task until DONE.", flush=True)
                if display is not None:
                    display.show(label.upper(), instruction, progress)
                cue_time = stream.lsl.local_clock()
                # Keep consuming unlabeled samples during the cue delay.
                stream.wait(args.cue_delay)
                x, ts = stream.read_window(args.seconds)
            except (EEGTimingError, TimeoutError) as exc:
                rejected_attempts += 1
                with (output / "rejected_attempts.jsonl").open("a") as f:
                    f.write(json.dumps(dict(trial=index, label=label, attempt=attempt,
                                           session_id=session_id, reason=str(exc))) + "\n")
                print(f"DONE. Timing rejected: {exc}. This attempt was not saved as training data.", flush=True)
                if attempt == 3:
                    raise RuntimeError("Three timing failures on one trial. Completed trials are saved; "
                                       "run 'python -m src.eeg timing --stream-name "
                                       f"{stream.name}' to diagnose timestamps before a new session.") from exc
                print("Relax; the task will be cued again.", flush=True)
                continue
            break
        path = output / f"trial_{index:03d}_{label}.npz"
        with path.open("xb") as f:
            np.savez_compressed(
                f, samples_uv=x, timestamps=ts, fs=stream.fs,
                label=label, subject=args.subject, session_id=session_id,
                channel_names=np.asarray(args.channel_names), channels=np.asarray(stream.channels),
                cue_lsl_time=cue_time, cue_delay_seconds=args.cue_delay, stream_name=stream.name,
                input_filtering=args.input_filtering, acquisition_attempt=attempt,
                trial_index=index, block_index=index // len(LABELS), imagery_task=imagery_task, **baseline,
            )
        print(f"DONE. Saved {path.name}; {quality_error(x, args.max_ptp_uv) or 'basic checks passed'}", flush=True)
        if baseline.get("baseline_quality_error"):
            print(f"  Baseline flagged: {baseline['baseline_quality_error']}; imagery trial retained.", flush=True)
    print(f"Recording finished: {len(schedule)} trials saved to {output}; {rejected_attempts} timing attempts rejected.")
    if display is not None:
        display.show("DONE", f"{len(schedule)} trials saved. Take a break.")
        stream.wait(2)


def publish_candidate(label):
    """Optional ROS boundary: destination suggestion only; never cmd_vel."""
    try:
        import rclpy
        from std_msgs.msg import String
    except ImportError as exc:
        raise RuntimeError("Source your ROS 2 environment to use --ros") from exc
    rclpy.init()
    node = rclpy.create_node("eeg_destination_candidate")
    try:
        pub = node.create_publisher(String, "/bci/destination_candidate", 10)
        deadline = time.monotonic() + 5
        while pub.get_subscription_count() == 0 and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if pub.get_subscription_count() == 0:
            raise RuntimeError("No subscriber for /bci/destination_candidate; candidate was not delivered")
        pub.publish(String(data=label))
        rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def send_robot_selection(label, host, setup, domain_id):
    """Call the ROS service client on a remote Linux host over SSH."""
    if label not in ("left", "right") or not host or host.startswith("-"):
        raise ValueError("Invalid robot destination or SSH host")
    command = (f"source {shlex.quote(setup)} && "
               f"ROS_DOMAIN_ID={domain_id} ros2 run plannedcntrl eeg_select {label}")
    try:
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
             "-o", "StrictHostKeyChecking=yes", "--", host, "bash -lc " + shlex.quote(command)],
            capture_output=True, text=True, timeout=20,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Robot selection acknowledgement timed out; check controller state before retrying") from exc
    if result.returncode != 0:
        raise RuntimeError(f"Robot selection not acknowledged; check controller state: "
                           f"{result.stdout.strip()} {result.stderr.strip()}")
    return result.stdout.strip()


def predict(args, stream, model, display=None):
    metadata = model["metadata"]
    if stream.fs != metadata["fs"] or stream.channels != metadata["channels"]:
        raise ValueError("Live channel selection and sample rate must match the trained model")
    expected_filtering = metadata.get("input_filtering", "unknown")
    if expected_filtering != "unknown" and expected_filtering != args.input_filtering:
        raise ValueError("Declared live input filtering differs from the calibration. Match GUI settings and --input-filtering.")
    gate = DecisionGate(args.threshold, args.consecutive)
    monitor = getattr(args, "monitor", False)
    robot_host = getattr(args, "robot_host", None)
    if monitor and args.ros:
        raise ValueError("Live monitoring cannot publish robot commands")
    if display is not None and not monitor:
        raise ValueError("Live prediction display requires --monitor")
    seconds = metadata["n_samples"] / stream.fs
    cue_delay = float(metadata.get("cue_delay_seconds", 0.0)) if display is not None else 0.0
    feedback_seconds = 4.0
    print(f"Subject: {metadata['subject']}; electrode order: {metadata['channel_names']}")
    if monitor:
        duration = "until stopped" if args.timeout_seconds is None else f"for up to {args.timeout_seconds:g}s"
        if display is not None:
            print(f"Live monitor {duration}: think for {seconds + cue_delay:g}s, view prediction for {feedback_seconds:g}s, repeat.")
        else:
            print(f"Live monitor {duration}; one prediction per {seconds:g}s window. Ctrl+C cancels.")
        print("Model scores are uncalibrated. Predictions below the threshold are uncertain.")
    else:
        print(f"One selection attempt, up to {args.timeout_seconds:g}s. Ctrl+C cancels.")
        print("Model scores are uncalibrated. Output is a candidate requiring navigation confirmation.")
    if set(model["classifier"].classes_) == {"left", "right"}:
        print("Binary classifier: no learned rest state. Begin left/right imagery now.")
    if display is not None:
        display.ready(stream)
    deadline = float("inf") if args.timeout_seconds is None else time.monotonic() + args.timeout_seconds
    timeout_event = "monitor_finished" if monitor else "selection_timeout"
    while True:
        if time.monotonic() + seconds + cue_delay > deadline:
            print(json.dumps(dict(event=timeout_event, destination=None)), flush=True)
            return
        try:
            if display is None:
                x, _ = stream.read_window(seconds)
            else:
                display.thinking(seconds + cue_delay)
                if cue_delay:
                    stream.wait(cue_delay, on_poll=display.poll)
                x, _ = stream.read_window(seconds, on_poll=display.poll)
        except (EEGTimingError, TimeoutError) as exc:
            if not monitor:
                raise
            error = str(exc)
        else:
            if time.monotonic() > deadline:
                print(json.dumps(dict(event=timeout_event, destination=None)), flush=True)
                return
            error = quality_error(x, model["max_ptp_uv"])
        if error:
            gate.reset()
            print(f"Rejected: {error}", flush=True)
            if display is not None:
                display.rejected(error)
                stream.wait(min(feedback_seconds, max(0.0, deadline - time.monotonic())),
                            on_poll=display.poll, allow_missing=True)
            continue
        classifier = model["classifier"]
        probabilities = classifier.predict_proba(x[np.newaxis])[0]
        index = int(probabilities.argmax())
        label, confidence = str(classifier.classes_[index]), float(probabilities[index])
        if monitor:
            scores = {str(name): round(float(score), 3)
                      for name, score in zip(classifier.classes_, probabilities)}
            print(json.dumps(dict(prediction=label, score=round(confidence, 3),
                                  above_threshold=confidence >= args.threshold,
                                  scores=scores)), flush=True)
            if display is not None:
                display.prediction(label, dict(zip(classifier.classes_, probabilities)),
                                   confidence, args.threshold)
                remaining = min(feedback_seconds, max(0.0, deadline - time.monotonic()))
                if robot_host and label in ("left", "right"):
                    if display.confirm_prediction(stream, label, remaining):
                        display.show("SENDING", f"Confirmed {label.upper()}. Waiting for ROS acknowledgement.")
                        message = send_robot_selection(label, robot_host, args.robot_setup, args.robot_domain_id)
                        print(json.dumps(dict(event="robot_selection_acknowledged", destination=label,
                                              message=message)), flush=True)
                        display.show("SENT", message)
                        stream.wait(2, on_poll=display.poll, allow_missing=True)
                        return
                else:
                    stream.wait(remaining, on_poll=display.poll, allow_missing=True)
            continue
        print(json.dumps(dict(prediction=label, score=round(confidence, 3))), flush=True)
        candidate = gate.update(label, confidence)
        if candidate:
            print(json.dumps(dict(event="destination_candidate", destination=candidate,
                                  requires_confirmation=True)), flush=True)
            if args.ros:
                publish_candidate(candidate)
            return


def positive_float(value):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("Must be positive and finite")
    return value


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Must be at least 1")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("streams", help="List all visible LSL streams, regardless of type")
    p.add_argument("--timeout", type=positive_float, default=5.0)
    p = sub.add_parser("timing", help="Compare clock-only and smoothed timestamps without recording trials")
    p.add_argument("--stream-name", help="Exact GUI LSL Time Series stream name")
    p.add_argument("--expected-channels", type=int, choices=(8, 16), default=8)
    p.add_argument("--seconds", type=positive_float, default=20.0)
    for name in ("check", "collect", "predict"):
        p = sub.add_parser(name)
        p.add_argument("--stream-name", help="Exact GUI LSL Time Series stream name")
        p.add_argument("--expected-channels", type=int, choices=(8, 16), default=8,
                       help="GUI Time Series channel count (default: 8)")
        p.add_argument("--channels", type=positive_int, nargs="+", help="1-based channels in wiring order")
        p.add_argument("--unit", choices=("uv", "v"), default="uv", help="GUI Time Series uses uv")
        p.add_argument("--input-filtering", choices=("gui-5-50-notch60", "unfiltered"),
                       default="gui-5-50-notch60",
                       help="Declare GUI preprocessing; saved with calibration (default: gui-5-50-notch60)")
        p.add_argument("--warmup-seconds", type=positive_float, default=15.0 if name == "collect" else 5.0,
                       help="Consume samples before starting (default: 15 for collect, 5 otherwise)")
        if name != "predict":
            p.add_argument("--seconds", type=positive_float, default=3.0 if name == "collect" else 4.0)
            p.add_argument("--max-ptp-uv", type=positive_float, default=250.0)
    p = sub.choices["check"]
    p.add_argument("--windows", type=positive_int, default=3)
    p.add_argument("--spectral", action="store_true",
                   help="Report 7-30 Hz amplitudes and 50/60 Hz or slow-drift power fractions")
    p = sub.choices["collect"]
    p.add_argument("--output", required=True, help="New recording-session directory")
    p.add_argument("--subject", required=True, help="Anonymous participant ID")
    p.add_argument("--channel-names", nargs="+", required=True,
                   help="Actual scalp positions in channel order; CH1 etc may mark positions not yet mapped")
    p.add_argument("--trials-per-class", type=positive_int, default=20)
    p.add_argument("--rest-seconds", type=positive_float, default=2.0)
    p.add_argument("--cue-delay", type=positive_float, default=0.5,
                   help="Seconds from imagery cue to start of recorded epoch (default: 0.5)")
    p.add_argument("--baseline-seconds", type=positive_float, default=0.0,
                   help="Save this duration of pre-cue rest within --rest-seconds (default: off)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--imagery-task", choices=tuple(IMAGERY_TASKS), default="curl",
                   help="Kinesthetic task used for LEFT/RIGHT cues and saved with each trial")
    p.add_argument("--visual-cues", action="store_true", help="Show prompts in a local cue window")
    p = sub.add_parser("train")
    p.add_argument("--data", required=True)
    p.add_argument("--test-session", help="Separate, untouched recording-session directory")
    p.add_argument("--output", required=True, help="New .pkl model path")
    p.add_argument("--max-ptp-uv", type=positive_float, default=250.0)
    p.add_argument("--threshold", type=positive_float, default=0.8)
    p.add_argument("--method", choices=MODEL_METHODS, default="csp",
                   help="csp: binary CSP/logistic; csp-lda and bandpower-binary: binary LDA; bandpower: 3-class LDA")
    p.add_argument("--csp-components", type=positive_int, default=2)
    p = sub.choices["predict"]
    p.add_argument("--model", required=True, help="A trusted, locally trained .pkl model")
    p.add_argument("--threshold", type=positive_float, default=0.8)
    p.add_argument("--consecutive", type=positive_int, default=2)
    p.add_argument("--timeout-seconds", type=positive_float,
                   help="Stop after this duration (default: 30s, or until stopped for the visual monitor)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--ros", action="store_true", help="Publish one candidate to /bci/destination_candidate")
    mode.add_argument("--monitor", action="store_true", help="Continuously print predictions without publishing a destination")
    p.add_argument("--visual-cues", action="store_true", help="Show live predictions in a popup (requires --monitor)")
    p.add_argument("--robot-host", help="SSH user@host for confirmed robot selection (requires visual monitor)")
    p.add_argument("--robot-setup", help="Absolute ROS workspace install/setup.bash on the SSH host")
    p.add_argument("--robot-domain-id", type=int, default=0, help="ROS_DOMAIN_ID on the remote ROS host")
    p = sub.add_parser("analyze", help="Offline signal report and grouped three-model comparison")
    p.add_argument("--data", required=True, help="Calibration recording directory")
    p.add_argument("--output", required=True, help="New report directory")
    p.add_argument("--audit-session", help="Previously inspected recording; audited after model selection, never used to select")
    p.add_argument("--folds", type=positive_int, default=5)
    p.add_argument("--permutations", type=positive_int, default=99,
                   help="Block-wise label permutations, including selection across all three models")
    p.add_argument("--seed", type=int, default=149)
    p.add_argument("--max-ptp-uv", type=positive_float, default=250.0)
    p.add_argument("--threshold", type=positive_float, default=0.8)
    args = parser.parse_args()
    if args.command == "predict" and args.visual_cues and not args.monitor:
        parser.error("predict --visual-cues requires --monitor")
    if args.command == "predict" and args.robot_host:
        if not (args.monitor and args.visual_cues and args.robot_setup):
            parser.error("--robot-host requires --monitor, --visual-cues and --robot-setup")
        if not args.robot_setup.startswith("/") or not 0 <= args.robot_domain_id <= 232:
            parser.error("Use an absolute --robot-setup path and ROS domain ID from 0 to 232")
    if args.command == "predict" and not args.visual_cues and args.timeout_seconds is None:
        args.timeout_seconds = 30.0
    stream = None
    try:
        if args.command == "streams":
            streams = list_streams(args.timeout)
            print(json.dumps(streams, indent=2))
            if not streams:
                print("No LSL streams discovered. Check the GUI Networking widget: "
                      "LSL protocol, Time Series data, networking started and headset streaming.")
            return
        if args.command == "timing":
            print(json.dumps(diagnose_timing(args.stream_name, args.expected_channels, args.seconds), indent=2))
            return
        if hasattr(args, "threshold") and not 0.5 < args.threshold <= 1:
            raise ValueError("--threshold must be in (0.5, 1]")
        if args.command == "train":
            report = train_model(args.data, args.output, args.test_session, args.max_ptp_uv,
                                 args.threshold, args.method, args.csp_components)
            print(json.dumps(report, indent=2))
            return
        if args.command == "analyze":
            from .analysis import analyze_recording
            report = analyze_recording(args.data, args.output, args.audit_session, args.folds,
                                       args.permutations, args.seed, args.max_ptp_uv, args.threshold)
            print(json.dumps(dict(selected_method=report["selected_method"],
                                  selection_adjusted_p=report["permutation_test"]["p_value"],
                                  report=str(Path(args.output) / "report.md")), indent=2))
            return
        model = load_model(args.model) if args.command == "predict" else None
        channels = args.channels or (model["metadata"]["channels"] if model else None)
        stream = EEGStream(args.stream_name, args.expected_channels, channels, args.unit,
                           warmup_seconds=args.warmup_seconds)
        if args.command == "check":
            check(args, stream)
        elif args.command == "collect":
            if args.visual_cues:
                from .cue_display import CueDisplay
                display = CueDisplay()
                try:
                    collect(args, stream, display)
                finally:
                    display.close()
            else:
                collect(args, stream)
        else:
            if args.visual_cues:
                from .cue_display import PredictionDisplay
                display = PredictionDisplay()
                try:
                    predict(args, stream, model, display)
                finally:
                    display.close()
            else:
                predict(args, stream, model)
    except KeyboardInterrupt:
        print("\nStopped. Completed trials remain saved.")
    except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
        parser.exit(1, f"EEG error: {exc}\n")
    finally:
        if stream is not None:
            stream.close()


if __name__ == "__main__":
    main()
