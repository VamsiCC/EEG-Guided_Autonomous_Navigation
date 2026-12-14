<a id="readme-top"></a>

<div align="center">

# BrainNav

### EEG-Guided Autonomous Navigation

**Select a destination through motor imagery. Let the robot navigate there autonomously.**

[![Python][python-badge]][python-url]
[![ROS 2][ros-badge]][ros-url]
[![OpenBCI][openbci-badge]][openbci-url]
[![scikit-learn][sklearn-badge]][sklearn-url]
[![YOLO][yolo-badge]][yolo-url]

UC Berkeley · EECS 149/249A · Fall 2026 · Group 11

[Explore the Documentation](docs/architecture.md)
· [Quick Start](#getting-started)
· [Live Demo](#live-eeg-demo)
· [Results](#results-and-evaluation)
· [Report an Issue](https://github.com/VamsiCC/EEG-Guided_Autonomous_Navigation/issues)

</div>

<details>
  <summary>Table of Contents</summary>

- [About the Project](#about-the-project)
- [System Architecture](#system-architecture)
- [Built With](#built-with)
- [Hardware and Electrode Setup](#hardware-and-electrode-setup)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
  - [Collect EEG Data](#collect-eeg-data)
  - [Train and Evaluate a Model](#train-and-evaluate-a-model)
  - [Live EEG Demo](#live-eeg-demo)
  - [TurtleBot Navigation and ROS 2](#turtlebot-navigation-and-ros-2)
- [Machine Learning](#machine-learning)
- [Results and Evaluation](#results-and-evaluation)
- [Troubleshooting](#troubleshooting)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)
- [Team](#team)
- [Acknowledgments](#acknowledgments)

</details>

## About the Project

BrainNav is a brain-computer interface (BCI) and autonomous robotics project that
uses non-invasive electroencephalography (EEG) to select one of two destinations.
The operator imagines moving their left or right hand without physically moving
it. A personalized machine-learning model interprets the EEG and proposes a
direction. The TurtleBot uses computer vision, path planning and feedback
control to navigate around the selected cone.

The project separates **high-level intent selection** from **low-level robot
control**. EEG chooses LEFT or RIGHT; it does not continuously steer the robot.

| Subsystem | Purpose |
| --- | --- |
| EEG acquisition | Read brain activity at 250 Hz from an OpenBCI Cyton headset |
| Intent decoding | Classify left- and right-hand motor imagery in Python |
| Decision gate | Reject invalid or low-score windows and require consistent selections |
| Perception | Detect the two cones and estimate their locations from camera images |
| Navigation | Generate a collision-checked route around the selected cone and follow it |
| Human interface | Present calibration cues, live predictions and feedback |

**Current demo selection (December 2026):** the personalized **CSP + Logistic
Regression ball-squeezing pilot** using C3, Cz and C4. It achieved **78.89%
balanced accuracy in preliminary within-session cross-validation**. Independent
session performance was lower, so this is an exploratory live-demo model, not
a demonstrated 80%-reliable autonomous decoder. See the [evaluation](#results-and-evaluation)
for both results.

<p align="right"><a href="#readme-top">Back to top</a></p>

## System Architecture

```mermaid
flowchart TD
    A["Operator: imagine LEFT or RIGHT ball squeeze"] --> B["OpenBCI Cyton — 8 channels, 250 Hz"]
    B -->|"USB radio dongle"| C["OpenBCI GUI — 60 Hz notch, 5–50 Hz bandpass"]
    C -->|"LSL TimeSeries: obci_eeg1"| D["Python — C3, Cz, C4; 3-second window"]
    D --> E{"Timing and signal quality valid?"}
    E -->|No| R["Reject window; remain stationary"]
    E -->|Yes| F["7–30 Hz filter → CSP → log power"]
    F --> G["StandardScaler → Logistic Regression"]
    G --> H["LEFT / RIGHT scores"]
    H --> I["Live prediction popup"]
    H --> J{"Armed decision gate: score ≥ 0.60, 2 agreeing windows"}
    J -->|No| R
    J -->|Yes| K["ROS 2 destination candidate"]
    K -.-> L["Destination selection / goal lock"]
    M["TurtleBot camera"] --> N["YOLO cone perception"]
    N -->|"/cones"| O["Bézier route and clearance check"]
    L -.-> O
    O --> P["20 Hz trajectory controller"]
    Q["Odometry / TF"] --> P
    P -->|"/cmd_vel"| S["TurtleBot motion and arrival"]
```

Dashed connections represent the intended EEG-to-navigation handoff. The EEG CLI
and cone-navigation stack are available in this repository. The committed
navigation entry point accepts a manually selected cone; deployment-specific
EEG goal-lock and confirmation wiring must be verified on the robot host
before enabling autonomous EEG-driven motion.

### Runtime responsibilities

- **Acquisition laptop (macOS):** OpenBCI GUI owns the serial connection and
  exports filtered voltages over Lab Streaming Layer (LSL). Python can collect
  data, train models and run the live monitor independently of ROS.
- **ROS 2 machine (Linux):** runs the perception and control nodes, receives a
  direction candidate when the EEG bridge is enabled, and manages the selected goal.
- **TurtleBot3:** provides camera images, odometry/TF and velocity execution.
  A selected route is locked for a navigation attempt so new EEG predictions
  cannot continually change its destination. Reset or re-arm only for a new
  selection, with a human operator able to stop motion.

The navigation implementation uses a custom Bézier trajectory and feedback
controller. It does not require a Nav2 NavigateToPose action server.

## Built With

| Technology | Role |
| --- | --- |
| [OpenBCI Cyton and GUI][openbci-url] | EEG acquisition, electrode monitoring, filtering |
| [Lab Streaming Layer](https://labstreaminglayer.readthedocs.io/) / pylsl | Timestamped real-time EEG transport |
| [Python][python-url], NumPy, SciPy | Signal processing and application logic |
| [scikit-learn][sklearn-url] | CSP feature pipeline, logistic regression, LDA and evaluation |
| PyTorch, Braindecode, pyRiemann | Experimental EEGNet and Riemannian classifiers |
| Tkinter | Calibration and live-prediction windows |
| [ROS 2 Humble][ros-url] | Robot messaging, services, and control |
| [Ultralytics YOLO][yolo-url], OpenCV | Cone detection and camera-image processing |
| TurtleBot3 | Mobile robot platform |
| Git / GitHub | Collaborative development and version control |

<p align="right"><a href="#readme-top">Back to top</a></p>

## Hardware and Electrode Setup

### Equipment

- OpenBCI Cyton board with battery supply and USB radio dongle
- EEG headset with scalp electrodes, one reference ear clip, and a bias electrode
- Acquisition laptop running OpenBCI GUI (v5.0.8 used during collection)
- TurtleBot3, camera, two cones, and a ROS 2 Humble-capable Linux computer

The board runs in **8-channel mode at 250 Hz**. The selected live model uses
only the central three electrodes, but the GUI still streams all eight.

| Channel | Electrode | Cyton pin | Demo model input |
| --- | --- | --- | --- |
| CH1 | C3 (left sensorimotor region) | Bottom N1P | Yes |
| CH2 | Cz (central midline) | Bottom N2P | Yes |
| CH3 | C4 (right sensorimotor region) | Bottom N3P | Yes |
| CH4 | P3 | Bottom N4P | No |
| CH5 | Pz | Bottom N5P | No |
| CH6 | P4 | Bottom N6P | No |
| CH7 | O1 | Bottom N7P | No |
| CH8 | O2 | Bottom N8P | No |
| Reference | Ear clip | Bottom SRB (SRB2) | Shared reference |
| Bias | FPz | Bottom BIAS | Body bias |

Follow [OpenBCI's motor imagery guide](https://docs.openbci.com/Deprecated/MotorImagery/)
and [our setup guide](docs/eeg_data_collection.md). The project's CH3 is **C4**,
matching the tutorial's head diagram; the older tutorial table repeats P4.
Verify actual pin labels rather than relying on wire color. Use the
battery-powered board and power it off before changing connections.

## Repository Structure

```text
EEG-Guided_Autonomous_Navigation/
├── README.md
├── requirements.txt
├── data/
│   └── eeg/
│       ├── motor_session01/                 # Original 90-trial recording
│       ├── motor_session02/                 # Second 90-trial recording
│       ├── motor_C3_C4_session01/           # Focused C3/C4 recording
│       ├── motor_C3_C4_validation01/        # Separate 30-trial recording
│       ├── motor_C3_C4_20261203_train/
│       │   └── run01/                       # Baseline-enabled calibration
│       ├── motor_8CH_20261208_squeeze/
│       │   └── run01/                       # 30 trials for the 78.89% pilot
│       └── ...                            # Additional local recording sessions
├── models/
│   └── eeg/
│       ├── montage_20261208_squeeze01/
│       │   ├── pilot_csp.pkl                # Selected live-demo model
│       │   ├── pooled_csp.pkl               # Two-session comparison model
│       │   ├── results.json                 # Pilot montage and model comparison
│       │   └── pilot_validation_run02.json # Independent-session validation results
│       ├── analysis_C3_C4_20261203_01/      # Reports, plots, model
│       ├── external/Lee2019_MI/             # External EEGNet checkpoints
│       ├── external_comparison_20261203_01/
│       ├── external_comparison_20261203_02/
│       └── ...                            # Other models and evaluation artifacts
├── src/
│   ├── eeg/
│   │   ├── __init__.py
│   │   ├── __main__.py                      # CLI: streams, check, collect, train, predict
│   │   ├── stream.py                        # LSL receiver and timing validation
│   │   ├── signal.py                        # Filtering, quality checks, features
│   │   ├── model.py                         # Classifiers, training, decision gate
│   │   ├── cue_display.py                   # Tkinter calibration / live display
│   │   ├── analysis.py                      # Offline signal and model analysis
│   │   ├── external_compare.py              # External model comparisons
│   │   └── personalized_compare.py          # Participant-specific model comparisons
│   └── navigation/
│       ├── perception/                      # ROS 2 package
│       │   ├── package.xml
│       │   ├── setup.py
│       │   ├── perception/
│       │   │   ├── cone_publisher.py         # YOLO detection and cone poses
│       │   │   └── utilities/
│       │   │       └── segment_bounding_box_cones.pt
│       │   └── test/
│       └── plannedcntrl/                    # ROS 2 package
│           ├── package.xml
│           ├── setup.py
│           ├── plannedcntrl/
│           │   ├── trajectory.py            # Route generation and clearance
│           │   └── turtlebot_control.py     # Feedback control and execution
│           └── test/
│               └── test_cone_route.py
├── tests/
│   ├── test_eeg.py
│   ├── test_eeg_analysis.py
│   └── test_eeg_external.py
└── docs/
    ├── architecture.md
    ├── eeg_data_collection.md
    ├── eeg_pipeline.md
    ├── eeg_results_2026-12-03.md
    ├── eeg_personalized_results_2026-12-07.md
    ├── external_models_review.md
    ├── README.md
    ├── live_demo.md
    ├── navigation.md
    ├── results.md
    └── archive/
        ├── pooled_model_2026-12-08.md
        └── demo_plan_2026-12-03.md
```

The tree summarizes key tracked files rather than listing every recorded trial
and ROS package helper. The local ignore configuration excludes new
recordings and generated models by default. Selected existing recordings and
model artifacts have been explicitly committed, including both saved
ball-squeezing models. The December 8 run01
recording used for the 78.89% pilot and its evaluation JSON files are included
for reproducibility; other local sessions remain ignored. Do not publish new
participant EEG without the appropriate permission. Keep a local `.gitignore`
or configure `.git/info/exclude` to avoid accidentally committing environments,
build outputs, or additional recordings in each clone.

<p align="right"><a href="#readme-top">Back to top</a></p>

## Getting Started

### Prerequisites

- Git, Python 3, and a virtual environment for EEG development.
- OpenBCI GUI with a working Cyton/dongle connection.
- Native liblsl and Tkinter support if required by the operating system.
- For robot operations: ROS 2 Humble, colcon, ROS camera and TF drivers,
  OpenCV/cv_bridge, Ultralytics, and the TurtleBot bring-up stack.

The acquisition laptop used Python 3.13 with scikit-learn 1.9.1.
Use a compatible package environment for the committed pickles. ROS 2 Python
must match the ROS installation's interpreter; do not copy the macOS virtual
environment onto a Linux robot host.

### Installation

Clone the repository and enter it:

```bash
git clone https://github.com/VamsiCC/EEG-Guided_Autonomous_Navigation.git
cd EEG-Guided_Autonomous_Navigation
```

If you already cloned it into your macOS home directory:

```bash
cd /Users/XXXX/EEG-Guided_Autonomous_Navigation
```

Replace `XXXX` with your macOS username, or use the actual repository path.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.eeg --help
```

The single requirements file includes the core EEG dependencies, offline
analysis, experimental EEGNet/Riemannian classifiers and pytest. For a
lightweight live-only environment, install just NumPy, SciPy, scikit-learn
and pylsl using a model-compatible environment.

### Configure OpenBCI GUI

1. Connect the Cyton USB dongle and turn on the battery-powered headset.
2. Select **CYTON (live)** → **Serial (from Dongle)** → the correct serial port.
3. Select **8 CHANNELS**, then **START SESSION**.
4. In Time Series → Hardware Settings, confirm PGA Gain x24, Input Type Normal,
   Bias Include Yes, SRB2 On and SRB1 Off. Send changes if needed.
5. Check electrode contact and impedance. Turn all impedance tests off before
   recording.
6. In the main toolbar, set **Notch 60 Hz** and **BP Filt 5–50 Hz**.
7. Click **Start Data Stream**.
8. Open Networking and configure the following:

| Networking setting | Value |
| --- | --- |
| Protocol | LSL |
| Stream 1 Data Type | TimeSeries |
| Stream 1 Name | `obci_eeg1` |
| Stream 1 Type | EEG |
| Stream 1 Filters | On |
| Streams 2 and 3 | None |

9. Click **Start LSL Stream**. Leave the board and LSL streams running.

### Verify the signal in Python

```bash
python -m src.eeg streams
python -m src.eeg check --stream-name obci_eeg1 \
  --channels 1 2 3 --warmup-seconds 15 --windows 3 --spectral
```

Discovery should report 8 channels at nominally 250 Hz. The default four-second
check window for the three selected inputs has shape `(3, 1000)`. Verify the
observed rate is near 250 Hz and that both timing and basic quality checks pass
before recording. A clean-looking waveform alone is insufficient proof of
motor-imagery separability.

<p align="right"><a href="#readme-top">Back to top</a></p>

## Usage

### Collect EEG Data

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

### Train and Evaluate a Model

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

The expanded [personalized comparison](docs/eeg_personalized_results_2026-12-07.md)
and [external model review](docs/external_models_review.md) describe the additional
experimental classifiers and how to reproduce their results.

### Live EEG Demo

The team's current demo choice is **the original ball-squeezing CSP + LR
pilot**, saved at:

`models/eeg/montage_20261208_squeeze01/pilot_csp.pkl`

The earlier [preferred live model guide](docs/archive/pooled_model_2026-12-08.md) documents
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

### TurtleBot Navigation and ROS 2

The EEG model proposes a destination, while the controller uses robot-relative
cone locations to plan its route. LEFT and RIGHT refer to cones as seen by the
robot at the beginning of a run. The system uses a cone snapshot and estimates
positions from the camera and calibration. The Bézier planner checks clearance
against both cones and the control node follows the chosen trajectory at 20 Hz.

#### Connect to the Linux ROS 2 host

If using a separate robot computer, connect from the Mac terminal:

```bash
ssh USERNAME@ROS_HOST
```

Replace `USERNAME` with your lab computer account and `ROS_HOST` with the
hostname or IP address provided by your team. SSH opens a remote terminal;
it does not by itself transport EEG samples or ROS topics. For distributed
inference, make sure the Linux host can discover the Mac's LSL outlet
and use the lab's configured ROS domain. Run the GUI on the acquisition Mac.

#### Build and run the navigation stack

On the Linux ROS 2 host, with the camera, robot bring-up and TF/odometry running:

```bash
source /opt/ros/humble/setup.bash
cd ~/EEG-Guided_Autonomous_Navigation
colcon build --packages-select perception plannedcntrl
source install/setup.bash
```

Start perception in one ROS terminal:

```bash
ros2 run perception cone_publisher
```

In a second terminal, source the workspace and select the desired cone manually.
First test in a controlled, clear area with a supervisor and working stop control.

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run plannedcntrl turtlebot_control --ros-args -p cone_side:=left
```

Use `cone_side:=right` for the opposite route. The committed controller waits
for ten consecutive observations of exactly two forward cones and plans past
the outside of the selected cone. It waits if the approach is too close or
clearance is insufficient. `cone_side:=auto` selects the original forward goal,
not an EEG-driven mode. To acquire a fresh snapshot with the same manual choice,
while supervising the robot:

```bash
ros2 service call /replan std_srvs/srv/Trigger "{}"
```

#### EEG-to-ROS interface

| Interface | ROS message or service | Purpose |
| --- | --- | --- |
| `/bci/destination_candidate` | `std_msgs/msg/String` | One accepted `left` or `right` candidate |
| `/cones` | `geometry_msgs/msg/PoseArray` | Estimated cone locations |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | Velocity commands from controller |
| `/replan` | `std_srvs/srv/Trigger` | Reset the cone snapshot and replan |
| TF (odom → base_link) | Transform | Robot pose used by feedback control |

The EEG CLI supports `--ros` as a one-shot candidate publisher. To test message
transport without a moving robot, run an echo subscriber:

```bash
ros2 topic echo /bci/destination_candidate std_msgs/msg/String
```

Then launch the publisher from a ROS-enabled Python environment with compatible
EEG dependencies, network access to the LSL stream, and the same ROS domain:

```bash
python -m src.eeg predict \
  --stream-name obci_eeg1 \
  --model models/eeg/montage_20261208_squeeze01/pilot_csp.pkl \
  --channels 1 2 3 \
  --input-filtering gui-5-50-notch60 \
  --warmup-seconds 15 \
  --threshold 0.60 \
  --consecutive 2 \
  --timeout-seconds 120 \
  --ros
```

Receiving a candidate verifies message transport only. The robot-side adapter
must safely accept a deliberate selection and lock the goal until completion
or cancellation. Do not connect an unvalidated candidate directly to motion.
The committed manual cone controller does not consume this topic by itself.
Check the actual deployed branch and available subscribers before the live
demonstration. Keep only one active velocity-command owner and use a stop
mechanism independent of EEG.

A separate [hand-drive-backup branch](https://github.com/VamsiCC/EEG-Guided_Autonomous_Navigation/tree/hand-drive-backup)
contains webcam thumb–index pinch control for manual fallback. That is an
alternative control path, not an EEG classifier.

<p align="right"><a href="#readme-top">Back to top</a></p>

## Machine Learning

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
on BrainNav. See [external model review](docs/external_models_review.md).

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

<p align="right"><a href="#readme-top">Back to top</a></p>

## Troubleshooting

| Symptom | Checks and next steps |
| --- | --- |
| No LSL streams discovered | Start both GUI streams, select LSL TimeSeries, run `python -m src.eeg streams`. Verify local network permissions. |
| Multiple EEG streams | Use the precise stream name, normally `obci_eeg1`; set streams 2 and 3 to None. |
| Nonmonotonic, stale timestamps or incorrect sample rate | Allow a 15–20 s warm-up. Check battery, dongle reception, GUI packet-loss logs and CPU load. Disable unnecessary GUI streams/widgets. Use the timing diagnostic below. |
| Flat or railed channels | Check scalp contact, reference SRB2, FPz BIAS, correct board input and hardware settings. Ensure selected channels are enabled and impedance testing is off. |
| Strong 60 Hz power | Verify 60 Hz notch and Networking Filters On. Improve contact and move away from electrical interference. |
| All predictions are LEFT or RIGHT | Do not assume the chosen class is working. Check wiring, quality, electrode placement and environment; compare with validation data and recalibrate. |
| Recording directory already exists | Use a new `--output` session directory. Do not overwrite existing data. |
| Cannot load pylsl/liblsl | Activate the intended Python environment and install native liblsl if needed; see the [pipeline guide](docs/eeg_pipeline.md). |
| Pickle version mismatch | Use a compatible trusted scikit-learn model environment or retrain/export with the target environment. |
| ROS candidate not received | Verify subscriber, ROS domain, network, source the ROS overlay and match interpreter dependencies. |

```bash
python -m src.eeg timing --stream-name obci_eeg1 --seconds 20
python -m src.eeg check --stream-name obci_eeg1 --windows 1 --spectral
```

Timing and amplitude screening are useful safeguards, not proof that a window
contains distinguishable motor imagery. The default amplitude limit is 250 µV
peak-to-peak, and standard deviation must be at least 0.1 µV on each selected
channel.

## Testing

Run EEG software tests from the project root:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests/test_eeg.py tests/test_eeg_analysis.py
```

The additional external-model test suite:

```bash
python -m pytest tests/test_eeg_external.py
```

On the ROS 2 host after building the workspace:

```bash
colcon test --packages-select perception plannedcntrl
colcon test-result --verbose
```

Software tests cover synthetic signal processing, model behavior, timing checks
and route logic. Passing software tests does not establish live EEG accuracy,
correct wiring, or safe navigation in every environment.

## Roadmap

- [x] Establish live 8-channel Cyton acquisition and LSL reception.
- [x] Record participant-specific randomized LEFT, RIGHT and REST trials.
- [x] Add timing validation, signal-quality checks, and pre-cue baselines.
- [x] Train personalized CSP, filter-bank, Riemannian and EEGNet models.
- [x] Compare imagery tasks and electrode montages.
- [x] Implement calibration and repeating live-prediction popups.
- [x] Implement ROS 2 cone detection, path planning and trajectory following.
- [x] Add a one-shot EEG destination-candidate publisher.
- [ ] Verify the exact deployed EEG-to-ROS goal-lock/stop integration for demo day.
- [ ] Validate the 0.60 live gate on fresh LEFT, RIGHT and REST trials.
- [ ] Establish ≥80% balanced accuracy with strong recall for both directions
  on independent recordings.
- [ ] Report repeatable end-to-end latency, false selections, route completion
  and collision-free navigation across sessions.

**Demo day:** December 17, 2026. See the [demo work plan](docs/archive/demo_plan_2026-12-03.md) for
the earlier collection and experimentation schedule.

## Documentation

| Document | Contents |
| --- | --- |
| [Architecture](docs/architecture.md) | Hardware, software, model, data and system design |
| [EEG setup and collection](docs/eeg_data_collection.md) | Wiring, OpenBCI GUI, LSL configuration, recording and diagnostics |
| [EEG implementation guide](docs/eeg_pipeline.md) | Detailed pipeline, validation and Python/ROS interface |
| [December 3 EEG results](docs/eeg_results_2026-12-03.md) | Early signal-quality audit and classifier performance |
| [Personalized models](docs/eeg_personalized_results_2026-12-07.md) | December 7 custom model experiments and cross-session metrics |
| [External models](docs/external_models_review.md) | Public BCI models, compatibility and comparative results |
| [Earlier preferred pooled live model](docs/archive/pooled_model_2026-12-08.md) | December 8 pooled model architecture, setup and validation |
| [Demo plan](docs/archive/demo_plan_2026-12-03.md) | Collection, analysis and integration milestones |

## Contributing

Coordinate changes with the project team. Create a feature branch, make
focused changes, add tests where appropriate, and open a pull request.

```bash
git switch -c feature/your-change
git add README.md                     # or the specific files you changed
git commit -m "Describe the change"
git push -u origin feature/your-change
```

Update documentation when changing electrode mapping, preprocessing, model
artifacts, thresholds or ROS interfaces. Keep validation datasets separate from
training and avoid committing private recordings or credentials.

## License

No explicit repository license is currently provided. Contact the project
team before reusing or distributing project code, EEG recordings or model
artifacts. Third-party libraries and pretrained checkpoints retain their
respective terms.

## Team

**BrainNav — UC Berkeley EECS 149/249A, Group 11 (Fall 2026)**

- Hieu Le
- David Da Na
- Vamsi Chilamkur
- Ethan Boldi

Project repository: [VamsiCC/EEG-Guided_Autonomous_Navigation](https://github.com/VamsiCC/EEG-Guided_Autonomous_Navigation)

## Acknowledgments

- [OpenBCI Motor Imagery Tutorial](https://docs.openbci.com/Deprecated/MotorImagery/) — initial montage and CSP-based decoding reference.
- [Sentdex / BCI](https://github.com/Sentdex/BCI) — early brain-computer interface exploration.
- [NeuroMotion](https://github.com/cuevase/neuromotion), [EEGDrone](https://github.com/Carter-Lawrence/EEGDrone), [EEGNetv4](https://huggingface.co/PierreGtch/EEGNetv4), and [BCI Arm Control](https://github.com/milli-24/bci-arm-control) — related approaches explored during model comparison.
- UC Berkeley EECS 149 course staff and project teammates.
- [Best-README-Template](https://github.com/othneildrew/Best-README-Template) — README organization and layout inspiration.

<p align="right"><a href="#readme-top">Back to top</a></p>

[python-badge]: https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/
[ros-badge]: https://img.shields.io/badge/ROS_2-Humble-22314E?style=for-the-badge&logo=ros&logoColor=white
[ros-url]: https://docs.ros.org/en/humble/
[openbci-badge]: https://img.shields.io/badge/OpenBCI-Cyton-007CBA?style=for-the-badge
[openbci-url]: https://openbci.com/
[sklearn-badge]: https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white
[sklearn-url]: https://scikit-learn.org/
[yolo-badge]: https://img.shields.io/badge/YOLO-Ultralytics-111F68?style=for-the-badge&logo=ultralytics&logoColor=white
[yolo-url]: https://docs.ultralytics.com/
