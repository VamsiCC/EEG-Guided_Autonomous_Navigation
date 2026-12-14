# Archived pooled EEG model and setup

> **Historical reference.** For the current ball-squeezing pilot and demo commands, see [Live EEG demo](../live_demo.md).


**Selected on December 8, 2026, for BrainNav live motor-imagery testing.**

Use the pooled ball-squeezing **Common Spatial Patterns (CSP) + Logistic Regression**
model with the C3, Cz and C4 electrodes. This is the model selected by the wearer
after trying the live prediction display.

| Setting | Selected configuration |
| --- | --- |
| Saved model | `models/eeg/montage_20261208_squeeze01/pooled_csp.pkl` |
| Imagery task | Imagine squeezing and releasing a ball with the left or right hand |
| Participant | `participant01` |
| Acquisition | OpenBCI Cyton, 8-channel mode, 250 Hz |
| Model inputs | CH1 = C3, CH2 = Cz, CH3 = C4 |
| LSL stream | `obci_eeg1`, Time Series, 8 channels |
| GUI filters | 60 Hz notch, 5–50 Hz bandpass, Networking Filters On |
| Model filter | 7–30 Hz bandpass |
| Warm-up | 15 seconds |
| Thinking and feedback | 0.5-second cue delay + 3-second EEG window, then 4-second feedback |
| Live test duration | Up to 120 seconds after pressing Start live test |
| Display threshold | 0.8 model score |
| Independent balanced accuracy | 56.25% (16 accepted direction trials) |

The selection reflects the wearer's live-test preference. The controlled
validation results below establish the measured performance of this artifact.

## 1. Run the preferred live test

From the repository root on macOS, with the headset connected and LSL running:

```bash
cd /Users/XXXX/EEG-Guided_Autonomous_Navigation
.venv/bin/python -u -m src.eeg predict \
  --stream-name obci_eeg1 \
  --model models/eeg/montage_20261208_squeeze01/pooled_csp.pkl \
  --channels 1 2 3 \
  --input-filtering gui-5-50-notch60 \
  --warmup-seconds 15 \
  --timeout-seconds 120 \
  --monitor \
  --visual-cues
```

Replace `XXXX` with your macOS username. For environment installation, channel
wiring and stream troubleshooting, see [EEG setup and data collection](../eeg_data_collection.md).

1. Start the Cyton session using 8 channels in OpenBCI GUI.
2. Verify C3, Cz and C4 are connected to CH1, CH2 and CH3 respectively. The
   ear-clip reference connects to SRB2 and the FPz bias electrode to BIAS.
3. Enable the GUI filters above, set the Networking widget to LSL and select
   Time Series with Filters On. Use `obci_eeg1` as the stream name.
4. Run the command and wait for the popup. Click **Start live test**.
5. At **THINK NOW**, imagine the sensation of squeezing and releasing an
   imaginary ball with one hand. Keep both physical hands still and gaze centered.
6. When the predicted direction and scores appear, relax for four seconds.
7. Repeat when THINK NOW returns. Click **Stop test** to end early.

## 2. System architecture

```mermaid
flowchart TD
    A[OpenBCI Cyton: eight EEG channels] --> B[OpenBCI GUI: filtered Time Series]
    B --> C[LSL: obci_eeg1 at 250 Hz]
    C --> D[Python: select C3, Cz, C4]
    D --> E[Timing and signal quality checks]
    E -->|Usable window| F[CSP and log-power features]
    F --> G[StandardScaler]
    G --> H[Logistic Regression]
    H --> I[LEFT or RIGHT prediction and scores]
    E -->|Rejected window| J[Signal quality message]
    I --> K[Live prediction popup]
    J --> K
```

The OpenBCI GUI owns the serial connection to the board. Python receives samples
using `pylsl` and selects the three central electrodes in the order recorded in
the trained model. The receiver checks the sample rate and channel configuration
against the saved metadata, and rejects unreliable timing, stale data, flat
channels, non-finite values and windows exceeding 250 µV peak-to-peak.

The live monitor displays results in a Tkinter popup and prints JSON to the
terminal. Robot integration uses the separate destination-candidate interface
described in [system architecture](../architecture.md). The popup runs in monitoring
mode, which disables ROS publication.

## 3. Model architecture and feature extraction

The saved scikit-learn pipeline is:

```text
CSPLogPower(fs=250, n_components=2, reg=0.1, band=(7, 30))
    -> StandardScaler()
    -> LogisticRegression(C=1.0, solver="lbfgs",
                         class_weight="balanced", max_iter=1000)
```

### Stage 1 — Input and preprocessing

After the 0.5-second cue delay, collect 750 samples per channel at 250 Hz.
The resulting input array has shape `(3, 750)`. Remove each channel's window
mean and apply a fourth-order Butterworth 7–30 Hz bandpass using forward-backward
filtering. This range covers the mu and beta rhythms relevant to motor imagery.

### Stage 2 — Common Spatial Patterns (CSP)

CSP learns spatial filters that distinguish the covariance of left-hand and
right-hand training windows. It estimates each class's mean EEG covariance and
shrinks it toward a scaled identity matrix with regularization 0.1. It solves
a generalized eigenvalue problem:

\[
C_L w = \lambda (C_L + C_R)w
\]

Here, \(C_L\) and \(C_R\) are the regularized class covariance matrices. The
filters corresponding to the largest and smallest eigenvalues are retained.
The learned filter matrix \(W\) has shape `(2, 3)`. Multiplying by the
filtered EEG window \(X\) produces two components:

\[
Z = WX, \qquad Z \in \mathbb{R}^{2 \times 750}.
\]

For each component, calculate the log of its mean squared amplitude:

\[
f_k = \log\left(\max\left(\frac{1}{750}\sum_{t=1}^{750} Z_{k,t}^2, 10^{-12}\right)\right).
\]

The result is a two-element feature vector representing spatially filtered
EEG power. The fitted spatial weights come from the participant's own data.

### Stage 3 — Standardization and classification

`StandardScaler` standardizes the two features using the means and standard
deviations fitted during training. Logistic Regression then converts the
standardized features into LEFT and RIGHT class scores. The larger score
determines the displayed direction. Class weighting balances the contribution
of the two classes during training.

The model is binary. REST trials are used to measure unwanted activation and
are excluded from fitting the direction classifier. A score of 0.8 is a display
threshold, and the scores have not been calibrated as probabilities of correctness.

## 4. Training and validation evidence

The pooled model was fitted on 39 accepted direction trials (20 LEFT and
19 RIGHT) from `data/eeg/motor_8CH_20261208_squeeze/run01` and `run02`.
The third recording, `run03`, was used for independent validation.

| Evaluation | Balanced accuracy | LEFT recall | RIGHT recall |
| --- | ---: | ---: | ---: |
| Original pilot, preliminary grouped CV on run01 | 78.89% | — | — |
| Original pilot, independent run02 | 50.00% | 0.00% | 100.00% |
| Selected pooled model, grouped CV on run01 + run02 | 56.45% | 55.00% | 57.89% |
| Selected pooled model, independent run03 | 56.25% | 12.50% | 100.00% |

Run03 recorded 30 trials. Four direction trials were rejected by the signal
quality checks, leaving 8 LEFT, 8 RIGHT and 10 REST. The independently evaluated
direction confusion matrix for the preferred model is:

| Actual / predicted | LEFT | RIGHT |
| --- | ---: | ---: |
| LEFT | 1 | 7 |
| RIGHT | 0 | 8 |

Zero accepted run03 direction windows exceeded or equaled the 0.8 score
threshold. Zero of the ten REST windows reached that threshold. The preferred
model remains exploratory for live testing. Its accuracy and reliability for
autonomous destination selection require further independent live evaluation.

The preliminary pilot result is recorded in `results.json`, and the independent
pooled result in `pooled_validation_run03.json`, both in the saved model folder.

## 5. Preserve this exact model

The selected serialized model already exists at the path in Section 1. Its
SHA-256 fingerprint is:

```text
ae8c1c08d04721c94456ba740415d4c3481299ed1e7ccfc6ed9995a9e4d0e8c4
```

Verify the fingerprint on macOS:

```bash
shasum -a 256 models/eeg/montage_20261208_squeeze01/pooled_csp.pkl
```

The `models/eeg/` directory is currently Git-ignored, so the model and its
validation files are local artifacts. Keep a copy of this exact artifact when
setting up another laptop. Load only the trusted locally trained pickle.

The working environment used to inspect this model is Python 3.13.0,
NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1 and pylsl 1.18.7.

## 6. Main implementation files

| File | Responsibility |
| --- | --- |
| [`src/eeg/stream.py`](../../src/eeg/stream.py) | LSL reception, channel selection and timestamp validation |
| [`src/eeg/signal.py`](../../src/eeg/signal.py) | Signal quality checks, bandpass, CSP and log-power extraction |
| [`src/eeg/model.py`](../../src/eeg/model.py) | Scikit-learn pipeline, training and saved-model loading |
| [`src/eeg/__main__.py`](../../src/eeg/__main__.py) | Live inference, monitor timing and command-line arguments |
| [`src/eeg/cue_display.py`](../../src/eeg/cue_display.py) | Calibration and live prediction popup |

