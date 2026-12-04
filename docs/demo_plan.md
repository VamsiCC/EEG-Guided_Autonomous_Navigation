# Work toward the December 17 demo

Updated December 3, 2026. The headset is available today. TurtleBot navigation
is reported complete; the remaining integration check is that a confirmed EEG
choice reaches the deployed robot's destination interface correctly.

The immediate priority is repeatable EEG discrimination. Three models have now
been compared offline. No useful decoder has yet been established. See the
[December 3 results](eeg_results_2026-12-03.md) and the full
[GUI/setup guide](eeg_data_collection.md).

The subsequent [external-model tests](external_models_review.md) include
Riemannian methods and actual EEGNet/arm-project weights. They have not yet
established a useful decoder, so the new-data checkpoint remains the priority.

## Milestones

| Dates | Work | Evidence needed to move forward |
| --- | --- | --- |
| Dec 3 | Verify contacts/stream, run baseline-enabled smoke recording, inspect the first new training run | Stable timing, correctly saved baseline/imagery arrays, inspection of signal and artifact counts |
| Dec 4–6 | Short calibration runs with breaks, grouped model comparisons, task-relative power inspection | Repeatable differences and useful validation within training; retain all rejected files for diagnosis |
| Dec 7 | Motor-imagery checkpoint | Decide from the evidence whether this task supports a reliable demo; if still near chance, discuss a different EEG selection task with the team/course staff rather than spending the remaining time only changing classifiers |
| Dec 8–10 | Freeze the chosen preprocessing/model and score a new recording once | Both directions recognized, uncertainty and idle false activations reported; validation files never used to choose the model |
| Dec 11–13 | Check destination messages against the completed navigation system | Deliberate selection, confirmation, destination mapping, cancellation, timeout, and duplicate handling work end to end |
| Dec 14–16 | Full rehearsals, freeze versions, preserve recordings/model, prepare a reproducible startup | Repeatable complete selections and navigation, recorded failure cases, recovery procedure |
| Dec 17 | Demonstration | Report measured behavior and limitations accurately |

This is a work schedule, not a guarantee that motor imagery will become
decodable. Keep a clearly labeled manual-input mode for testing the robot
interface independently while EEG work continues.
Rehearse manual driving with the [webcam hand-drive backup](hand_drive.md).

Proposed project targets to agree with the team: at least 80% balanced
direction accuracy on a fresh recording with at least 30 accepted trials per
direction; both direction recalls at least 70%; and a separate end-to-end test
of wrong destinations, timeouts, idle activations, and response time. These are
engineering targets, not universal scientific thresholds or a robot-safety
certification. A window passing these targets still needs complete-selection
testing. Human destination confirmation remains part of the planned interface.

## Today: setup and a short recording check

The GUI remains in 8-channel Cyton mode at 250 Hz. Keep C3 on CH1 and C4 on CH3,
the SRB2 reference and FPz BIAS contacts in place, all Ω tests off, the GUI
5–50 Hz/60 Hz notch filters set, and one LSL TimeSeries outlet `obci_eeg1` with
Networking Filters On. See the setup guide for the individual GUI controls.

Replace `XXXX` with your macOS username, or use your actual checkout path:

```bash
cd /Users/XXXX/EEG-Guided_Autonomous_Navigation
source .venv/bin/activate
python -m pip install -r requirements-eeg-analysis.txt
python -m src.eeg streams
python -m src.eeg check --stream-name obci_eeg1 --channels 1 3 --warmup-seconds 20 --windows 3 --spectral
```

If reception is stable, record nine trials, about 90 seconds including warm-up:

```bash
python -m src.eeg collect \
  --stream-name obci_eeg1 \
  --subject participant01 \
  --channels 1 3 \
  --channel-names C3 C4 \
  --input-filtering gui-5-50-notch60 \
  --warmup-seconds 20 \
  --rest-seconds 3 \
  --baseline-seconds 2 \
  --trials-per-class 3 \
  --output data/eeg/motor_C3_C4_20261203_smoke01
```

Use `participant01` only for the same wearer as the earlier recordings. Use a
new folder suffix whenever that output already contains files. Keep real hands
still during the imagery cues; relax throughout RELAX. The final two seconds
of relaxation are saved as the baseline. An allowed small timestamp lead is
consumed before the task cue is displayed; baseline timestamps are never
relabeled to force them before a cue.

Verify the saved shapes and timestamp boundary:

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
from src.eeg.model import load_trials

folder = Path('data/eeg/motor_C3_C4_20261203_smoke01')
rows, metadata, rejected = load_trials(folder)
print('Accepted:', len(rows), 'Rejected:', len(rejected))
for path in sorted(folder.glob('trial_*.npz')):
    with np.load(path, allow_pickle=False) as trial:
        assert trial['samples_uv'].shape == (2, 750)
        assert trial['baseline_samples_uv'].shape == (2, 500)
        assert trial['baseline_timestamps'][-1] < float(trial['cue_lsl_time'])
        print(path.name, 'baseline:', str(trial['baseline_quality_error']) or 'basic checks passed')
PY
```

Inspect why any trials/baselines were rejected before proceeding. A short smoke
test checks recording behavior; it is too small to establish classification
accuracy. A small signal or a large C3/C4 amplitude difference alone does not
diagnose its cause.

## Today: first new training run

After reviewing the smoke recording, collect 20 trials per class, 60 total:

```bash
python -m src.eeg collect \
  --stream-name obci_eeg1 \
  --subject participant01 \
  --channels 1 3 \
  --channel-names C3 C4 \
  --input-filtering gui-5-50-notch60 \
  --warmup-seconds 20 \
  --rest-seconds 3 \
  --baseline-seconds 2 \
  --trials-per-class 20 \
  --output data/eeg/motor_C3_C4_20261203_train/run01
```

Run the analysis before investing in more recording time:

```bash
python -m src.eeg analyze \
  --data data/eeg/motor_C3_C4_20261203_train \
  --output models/eeg/analysis_C3_C4_20261203_new01 \
  --folds 5 \
  --permutations 199
```

Open `report.md` in the output directory. Inspect the signal plots, class power
distributions, per-trial CSV baseline-change columns, artifact counts, both
direction recalls, permutation result, and candidate coverage together.

When signal quality is acceptable, take a break and repeat the collection
command with output `.../run02`, then `.../run03`. The analysis reads recording
folders recursively and keeps each recording's original cue blocks together.
Use a new analysis output suffix after adding runs. Three runs provide up to
60 recorded examples per class; accepted counts depend on signal quality.
Stop and fix acquisition if the plots or rejections show problems, rather
than repeatedly recording the same problem.

The exported `selected_model.pkl` fits the CV-selected pipeline to accepted
training direction trials. A numerical winner is an exploratory candidate,
not evidence of a validated decoder. This comparison fits scalers, CSP, and
classifiers independently inside each training fold. It compares three binary
methods on identical data/folds and includes model selection in the label
permutation test.

## Fresh test recording after freezing the model choice

Record a separate session using the same protocol and an output outside the
training root, such as `data/eeg/motor_C3_C4_20261203_test01`. Start with 30 trials
per class; additional prospective test data may be needed if too many trials
are rejected. Keep this recording out of model selection. Do not pass it as
`--audit-session` while repeatedly choosing models.

Once the model choice is frozen, use `train --test-session` with the chosen
method (`csp`, `csp-lda`, or `bandpower-binary`) and a new `.pkl` output to fit on
the training root and score that test recording once. Inspect accepted counts
and the full report. If the result is poor and the pipeline is changed, that
recording becomes development data and another prospective test is needed.

`--audit-session` exists specifically for retrospective inspection of an
already-known recording, such as the November 19 validation files. It reads
that recording only after the CV winner and fitted weights are fixed.

## Robot interface check

Navigation is reported complete. Confirm its deployed input with the teammate
responsible for the robot. This checkout's EEG publisher currently emits a
bare `left` or `right` string on `/bci/destination_candidate`; the checked-in
cone controller does not subscribe to it. Verify the actual deployed adapter
and confirmation behavior before a live EEG command is allowed to dispatch a
destination. Treat request freshness, one command per selection, cancel/stop,
and navigation arrival acknowledgement as explicit interface tests.

## Re-run the December 3 historical comparison

This reproduces the saved old-data analysis in a new output folder:

```bash
python -m src.eeg analyze \
  --data data/eeg/motor_C3_C4_session01 \
  --audit-session data/eeg/motor_C3_C4_validation01 \
  --output models/eeg/analysis_C3_C4_reproduction01 \
  --folds 5 \
  --permutations 199 \
  --seed 149
```

Reports, model weights, CSVs, and plots under `models/eeg` remain ignored by
Git. Back them up with the recordings. Source changes and these project notes
can be committed separately.
