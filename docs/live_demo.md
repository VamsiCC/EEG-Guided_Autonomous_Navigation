# Live EEG demo and current calibration

[Documentation index](README.md) · [Hardware and setup](eeg_data_collection.md) · [Navigation](navigation.md)

## Selected model and live monitor

The team's current demo choice is **the original ball-squeezing CSP + LR
pilot**, saved at:

`models/eeg/montage_20261208_squeeze01/pilot_csp.pkl`

The earlier [preferred live model guide](archive/pooled_model_2026-12-08.md) documents
the pooled model chosen during the December 8 testing. It remains useful for the
architecture and setup, but the pilot is the model selected for the current demo.

| Setting | Current demo configuration |
| --- | --- |
| Model | `pilot_csp.pkl` |
| Imagery | Left versus right imaginary ball squeeze |
| Electrode inputs | CH1, CH2, CH3 (C3, Cz, C4) |
| GUI acquisition | 8 channels, 250 Hz |
| Input filtering | GUI 5–50 Hz, 60 Hz notch; Networking Filters On |
| Model filtering | 7–30 Hz |
| Warm-up | 15 seconds |
| Thinking window | 0.5-second cue delay + 3 seconds of EEG |
| Prediction feedback | 4 seconds |
| Monitor duration | Up to 120 seconds |
| Live auto gate (team demo policy) | Score ≥ 0.60, two agreeing usable windows |

With OpenBCI streaming, launch the popup:

```bash
.venv/bin/python -u -m src.eeg predict \
  --stream-name obci_eeg1 \
  --model models/eeg/montage_20261208_squeeze01/pilot_csp.pkl \
  --channels 1 2 3 \
  --input-filtering gui-5-50-notch60 \
  --warmup-seconds 15 \
  --timeout-seconds 120 \
  --threshold 0.60 \
  --monitor \
  --visual-cues
```

Click **Start live test**, imagine the direction during THINK NOW, read the
prediction and scores during feedback, and repeat. Under-threshold predictions
are uncertain. Stop the test from the popup at any time. The command above is
monitor-only and does not publish robot commands.

If comparing against the pooled model, change only the saved-model path to
`models/eeg/montage_20261208_squeeze01/pooled_csp.pkl`. Do not mix the models'
accuracy claims. Use only trusted pickle files and verify the pilot artifact:

```bash
shasum -a 256 models/eeg/montage_20261208_squeeze01/pilot_csp.pkl
```

Expected SHA-256:

```text
335e15fb0ee4fd92a3c9712d58590310273b13ae6301d6cb2813d95415c3a71f
```

## Collect new ball-squeeze data

The collection interface presents randomized LEFT, RIGHT and REST prompts
through the terminal or a pop-up. To collect the ball-squeezing montage used
by the live model:

```bash
python -m src.eeg collect \
  --stream-name obci_eeg1 \
  --subject participant01 \
  --output data/eeg/ball_squeeze_calibration01 \
  --channels 1 2 3 \
  --channel-names C3 Cz C4 \
  --input-filtering gui-5-50-notch60 \
  --warmup-seconds 15 \
  --trials-per-class 10 \
  --rest-seconds 3 \
  --baseline-seconds 2 \
  --seconds 3 \
  --cue-delay 0.5 \
  --imagery-task squeeze \
  --visual-cues
```

- **LEFT:** imagine the sensation of squeezing and releasing a ball in the left
  hand.
- **RIGHT:** imagine the same action in the right hand.
- **REST:** relax both hands without imagery.

Keep your hands, jaw and gaze still. The task is kinesthetic imagination, not
physical squeezing. Ten trials per class gives 30 trials. Begin with a short
run, take breaks between blocks, and record a separate session for validation.
For a larger calibration, increase `--trials-per-class` to 20 or 30. Always use
a new output directory and an anonymous participant ID. Ctrl+C preserves
completed trials.

For montage exploration, use all eight channels and the matching names
(`C3 Cz C4 P3 Pz P4 O1 O2`). This requires a model fitted to the desired input
configuration later.

Each `.npz` file contains a labeled trial, channel metadata, sample rate,
timestamps and the EEG voltage matrix in microvolts. With the demo inputs
a three-second trial contains 750 samples per channel, shape `(3, 750)`.
The optional two-second pre-cue baseline contains 500 samples per channel.
Timing-invalid trials are not saved as training data. Amplitude-flagged trials
may be stored for auditing and are screened again during training.

## Train and evaluate a model

BrainNav trains personalized models using Python and our own recordings.
NeuroPype is not required. Record another run with the same settings but a
different output path, such as `data/eeg/ball_squeeze_validation01`. Then:

```bash
python -m src.eeg train \
  --data data/eeg/ball_squeeze_calibration01 \
  --test-session data/eeg/ball_squeeze_validation01 \
  --method csp \
  --threshold 0.8 \
  --output models/eeg/ball_squeeze_new01.pkl
```

This fits a new CSP + logistic regression model and evaluates it on a separate
recording. It does not overwrite the selected pilot. Use only matching input
metadata across training and validation. Keep the independent session out of
model and threshold selection.

For grouped cross-validation, signal-quality plots, and baseline model
comparisons with CSP/LR, CSP/LDA and band-power/LDA:

```bash
python -m src.eeg analyze \
  --data data/eeg/ball_squeeze_calibration01 \
  --output models/eeg/ball_squeeze_analysis01 \
  --folds 5 \
  --permutations 199
```

The expanded [personalized comparison](eeg_personalized_results_2026-12-07.md)
and [external model review](external_models_review.md) describe the additional
experimental classifiers and how to reproduce their results.
