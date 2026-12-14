# Model architecture and evaluation

[Documentation index](README.md) · [Live EEG demo](live_demo.md)

## Machine learning

### Why CSP + Logistic Regression?

Motor imagery can modulate EEG rhythms over sensorimotor areas, particularly
mu (approximately 8–12 Hz) and beta (approximately 13–30 Hz). Common Spatial
Patterns (CSP) learns spatial combinations that distinguish the variability
of left- and right-hand imagery. Logistic regression classifies the extracted
features with a lightweight model suited to real-time inference and limited
participant-specific data.

The selected model is trained on our participant's recorded EEG, rather than
using an unchanged classifier trained on somebody else's headset and montage.

### Selected model pipeline

```text
Input EEG: 3 × 750
    ↓ Remove each channel's mean
    ↓ Butterworth bandpass: 7–30 Hz
    ↓ Regularized CSP: 2 spatial components (2 × 750)
    ↓ Log mean-square power: 2 features
    ↓ StandardScaler
    ↓ LogisticRegression (balanced class weights)
Output: LEFT and RIGHT scores
```

1. **Preprocessing:** mean-center each input channel and apply a fourth-order
   Butterworth bandpass with forward-backward filtering.
2. **CSP:** estimate class covariance matrices with regularization 0.1 and
   solve the generalized eigenvalue problem
   `C_left w = λ (C_left + C_right) w`. Retain the extreme components.
3. **Features:** project the EEG through the learned spatial filters and compute
   the log mean-square power of each component.
4. **Scaling and classification:** standardize the two features using fitted
   training statistics, then use logistic regression (C=1, balanced class
   weights) to produce the two direction scores.
5. **Decision:** reject poor-quality windows and abstain when the selection gate
   does not pass. The binary model has no separately trained REST class.

All learned transformations are fitted within the training fold during
evaluation to limit leakage. REST data measures unintended selection risk.

### Other investigated models

| Model family | Why we tested it |
| --- | --- |
| CSP + Logistic Regression / LDA | Lightweight EEG-specific covariance-based features |
| Filter Bank CSP | Separate sub-bands to capture individual mu/beta patterns |
| Riemannian tangent space / covariance methods | Alternative representation of spatial covariance |
| EEGNet from scratch | Compact convolutional neural network trained on our data |
| Fine-tuned EEGNet | Adapt external EEG representation to our participant and montage |
| Baseline-relative band power | Compare task EEG with each trial's pre-cue resting activity |

We also examined external projects NeuroMotion, EEGDrone, EEGNetv4, and
BCI arm control. Compatible approaches were compared on our recordings;
a published accuracy from another dataset is not evidence of performance
on BrainNav. See [external model review](external_models_review.md).

## Results and Evaluation

### Evaluation metric

Balanced accuracy is the average of class-wise recall:

**Balanced accuracy = (LEFT recall + RIGHT recall) / 2**

A model that predicts RIGHT every time obtains 50% balanced accuracy in a
binary direction task, even if RIGHT recall is 100%. We report both recalls,
independent-session accuracy, direction coverage and REST false-candidate
rates rather than selecting a model solely by ordinary accuracy.

### Acquisition and experimental development

| Recording | Recorded trials | Purpose |
| --- | ---: | --- |
| Initial motor imagery session 01 | 90 | First left/right/rest calibration |
| Initial motor imagery session 02 | 90 | Repeat calibration with kinesthetic prompts |
| Focused C3/C4 session 01 | 90 | Isolate motor-area channels |
| Focused C3/C4 validation 01 | 30 | Separate session assessment |
| December 3 focused calibration | 60 | Pre-cue baseline and quality diagnostics |
| December 8 ball-squeeze run01 | 30 | Compare tasks and electrode montages |
| Ball-squeeze run02 and run03 | 30 each | Cross-session validation and pooled-model experiment |

In the focused C3/C4 session, 59 of 90 trials passed screening. In the
December 3 calibration, 52 of 60 passed, including 42 with usable pre-cue
baselines. This is why quality screening and separate validation are part
of the training workflow.

### Imagery and montage comparison

Preliminary grouped-CV balanced accuracy of the best classifier tested for
each task/montage combination. Different tasks had different numbers of
accepted trials; these are exploratory comparisons, not independent tests.

| Imagery task | C3/C4 (2) | C3/Cz/C4 (3) | 6 channels | 8 channels |
| --- | ---: | ---: | ---: | ---: |
| Hand opening / closing | 58.33% | 63.89% | 44.44% | 66.67% |
| **Ball squeezing** | 73.89% | **78.89%** | 57.78% | 67.78% |
| Finger tapping | 55.00% | 45.00% | 35.00% | 50.00% |

These experiments motivated the three-channel ball-squeezing model. The
highest preliminary result for that setup was CSP + logistic regression.
Local experiment summaries are stored under
`models/eeg/montage_20261208_{curl,squeeze,tap}01/results.json`.

### Pilot model: ball squeezing

| Evaluation | Balanced accuracy | LEFT recall | RIGHT recall |
| --- | ---: | ---: | ---: |
| **CSP + LR, pilot ball squeeze — preliminary grouped CV (selected for live demo)** | **78.89%** | **80.00%** | **77.78%** |
| Same pilot, independent run02 | 50.00% | 0.00% | 100.00% |
| Pooled CSP + LR, run01 + run02 grouped CV | 56.45% | 55.00% | 57.89% |
| Pooled CSP + LR, independent run03 | 56.25% | 12.50% | 100.00% |

The pilot calibration recorded 30 trials. After screening, 19 direction
trials (10 LEFT, 9 RIGHT) and 10 REST trials remained. The 78.89% result
is the preliminary cross-validation score for the selected three-channel
montage, not its accuracy on an untouched recording.

Confusion matrix for the pilot's preliminary cross-validation:

| Actual / Predicted | LEFT | RIGHT |
| --- | ---: | ---: |
| LEFT | 8 | 2 |
| RIGHT | 2 | 7 |

The team's later independent recordings show important distribution shift:
the pilot predicted RIGHT for every direction trial in run02. The pooled model
was trained on 39 accepted direction trials from run01 and run02, but it
also struggled on the fresh third run. The desired ≥80% balanced accuracy
across sessions has **not** yet been established.

### Cross-session generalization of personalized models

Results from two earlier C3/C4 sessions, evaluated using the same
leave-one-session-out protocol on 77 accepted direction trials (38 LEFT,
39 RIGHT) with 34 REST controls.

| Classifier | Balanced accuracy | LEFT recall | RIGHT recall |
| --- | ---: | ---: | ---: |
| CSP + Logistic Regression | 48.4% | 78.9% | 17.9% |
| Filter Bank CSP | 52.0% | 55.3% | 48.7% |
| Riemannian + Logistic Regression | 47.3% | 86.8% | 7.7% |
| EEGNet from scratch | 48.0% | 42.1% | 53.8% |
| EEGNet fine-tuned | 50.3% | 23.7% | 76.9% |

Fine-tuned EEGNet achieved 66.4% balanced accuracy on a smaller preliminary
grouped-CV comparison, but no approach met the cross-session 80% goal.
These results motivated the ball-squeezing task and central montage instead
of further classifier complexity alone.

### Score threshold trade-offs

| Gate | Threshold | Interpretation |
| --- | --- | --- |
| Offline evaluation gate | ≥ 0.80 | Measures coverage and false candidates per window |
| Live auto demo policy | ≥ 0.60 + two consistent usable windows | More responsive selection; requires supervised validation |

The classifier scores have not been calibrated as probabilities of correctness.
For the pilot's independent run02 at 0.80, all 20 direction windows and all
10 REST windows reached the threshold (100% REST false-candidate window rate).
For the pooled model's independent run03 at 0.80, none of the 16 direction
windows or 10 REST windows did. A stricter score gate can suppress selections
without improving biological separability. Lowering it can increase false
selections. The proposed 0.60 live-auto policy requires its own evaluation;
it is not equivalent to the offline 0.80 gate.

For the pilot's preliminary cross-validation, the 0.80 gate accepted only
4 of 19 direction windows; 2 of those 4 were correct, and 1 of 10 REST
windows passed. This illustrates why coverage must accompany thresholded
accuracy.

### System performance and limitations

The navigation subsystem is designed to separate the relatively slow EEG
decision from the higher-rate robot control loop. The live monitor waits
0.5 seconds after a cue, collects a three-second EEG window and displays the
prediction for four seconds before repeating. In bounded automatic selection,
two non-overlapping three-second windows require at least six seconds of EEG,
plus setup, processing and message delivery. Do not interpret the model's
inference time alone as cue-to-motion latency.

The team reported successful left and right cone-navigation demonstrations in
the lab. End-to-end demo performance also depends on acquisition quality,
the enabled ROS integration, the camera geometry, and the environment. A few
successful demonstrations do not establish reliable generalization. Record
fresh cue-to-motion latency, selection accuracy, failed attempts, REST false
activations and navigation outcomes separately on the final configuration.

The most important remaining challenge is stable EEG separation across
headset placements and recording environments. Earlier trials exhibited
railing, shared-channel signals, 60 Hz interference, low sampling rates and
movement artifacts. Changing rooms or re-seating the headset can alter
the signals that a personalized model learns.
