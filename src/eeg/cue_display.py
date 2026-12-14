"""Optional local visual prompts and live EEG prediction feedback."""

import time


class CueDisplay:
    def __init__(self):
        import tkinter as tk

        self.root = tk.Tk()
        self.root.title("BrainNav calibration")
        self.root.geometry("780x420")
        self.root.configure(bg="#172435")
        self.root.attributes("-topmost", True)
        self.closed = False
        self.started = False
        self.root.protocol("WM_DELETE_WINDOW", self.cancel)
        self.progress = tk.Label(self.root, font=("Helvetica", 18), fg="#d4e1ec", bg="#172435")
        self.progress.pack(pady=(34, 10))
        self.title = tk.Label(self.root, font=("Helvetica", 58, "bold"), fg="white", bg="#172435")
        self.title.pack(pady=12)
        self.detail = tk.Label(self.root, font=("Helvetica", 23), wraplength=690, fg="white", bg="#172435")
        self.detail.pack(pady=12)
        self.button = tk.Button(self.root, text="Start recording", font=("Helvetica", 19), command=self.start)
        self.button.pack(pady=12)

    def start(self):
        self.started = True

    def cancel(self):
        self.closed = True

    def show(self, title, detail, progress=""):
        if self.closed:
            raise KeyboardInterrupt
        self.title.configure(text=title)
        self.detail.configure(text=detail)
        self.progress.configure(text=progress)
        self.poll()

    def poll(self):
        if self.closed:
            raise KeyboardInterrupt
        self.root.update()
        if self.closed:
            raise KeyboardInterrupt

    def ready(self, stream):
        self.show("READY", "Keep your hands still and gaze centered. Follow each task until the next cue.")
        while not self.started:
            self.root.update()
            if self.closed:
                raise KeyboardInterrupt
            stream.wait(.05)
        self.button.pack_forget()

    def close(self):
        self.root.destroy()


class PredictionDisplay(CueDisplay):
    def __init__(self):
        super().__init__()
        import tkinter as tk

        self.root.title("BrainNav live prediction")
        self.root.geometry("780x480")
        self.button.configure(text="Start live test")
        self.confirmed = False
        self.confirm_button = tk.Button(self.root, font=("Helvetica", 19), command=self.confirm)

    def ready(self, stream):
        self.show("READY", "Use the imagined movement from calibration. Keep both hands still and your gaze centered.",
                  "Live EEG prediction")
        while not self.started:
            self.poll()
            stream.wait(.05)
        self.button.configure(text="Stop test", command=self.cancel)

    def thinking(self, seconds):
        self.title.configure(fg="white")
        self.show("THINK NOW", "Choose either hand and imagine the movement. Keep both hands still.",
                  f"Thinking window · {seconds:g} seconds")

    def prediction(self, label, scores, confidence, threshold):
        passed = confidence >= threshold
        self.title.configure(fg="#86efac" if passed else "#fcd34d")
        score_text = "    ".join(f"{name.upper()}: {score:.1%}" for name, score in scores.items())
        status = "Above score threshold" if passed else "Uncertain prediction"
        self.show(label.upper(), f"{score_text}\n{status}\nRelax both hands.",
                  "Prediction · uncalibrated scores")

    def rejected(self, reason):
        self.title.configure(fg="#fcd34d")
        self.show("REJECTED", reason, "Live EEG prediction · signal quality")

    def confirm(self):
        self.confirmed = True

    def confirm_prediction(self, stream, label, seconds):
        self.confirmed = False
        self.confirm_button.configure(text=f"Confirm {label.upper()} and send to robot")
        self.confirm_button.pack(before=self.button, pady=4)
        deadline = time.monotonic() + seconds
        try:
            while time.monotonic() < deadline:
                self.poll()
                if self.confirmed:
                    return True
                stream.wait(min(.05, max(0.0, deadline - time.monotonic())),
                            on_poll=self.poll, allow_missing=True)
            return False
        finally:
            self.confirm_button.pack_forget()
