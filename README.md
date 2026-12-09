# BrainNav

EECS 149 project: select one of two destinations using EEG motor imagery, then
let the navigation system drive the TurtleBot to the selected destination.

The EEG workflow is in [`src/eeg`](src/eeg).

- [EEG setup and data collection](docs/eeg_data_collection.md): hardware wiring,
  OpenBCI GUI/LSL setup, Python commands, recording, troubleshooting, and training.
- **[Preferred live EEG model and setup](docs/preferred_live_model.md):** selected
  pooled ball-squeezing CSP + Logistic Regression model, exact launch command,
  architecture, hardware configuration, and validation results.
- [System architecture](docs/architecture.md): project goals, hardware/software,
  model design, data formats, current evidence, and planned robot integration.
- [Detailed EEG implementation guide](docs/eeg_pipeline.md): additional experiment
  and implementation notes.
- [December 17 demo work plan](docs/demo_plan.md): today's recording commands,
  offline analysis, fresh validation, and integration milestones.
- [December 3 model comparison](docs/eeg_results_2026-12-03.md): results from
  the existing C3/C4 data and what they imply for the next collection.
- [External model review and tests](docs/external_models_review.md): neuromotion,
  EEGDrone, pretrained EEGNet, and arm-project compatibility and measured results.

The default setup is **8-channel Cyton mode** with **binary CSP + logistic
regression**, following the classifier design in OpenBCI's motor imagery
tutorial. It needs participant-specific left/right calibration. Rest trials
measure unwanted selections; they are not a learned class in the binary model.
The standard prediction mode runs one bounded destination-selection attempt.
The visual monitor supports repeated thinking and feedback windows for live testing.

```bash
python3 -m src.eeg --help
```

The offline `analyze` command compares binary CSP/logistic regression,
CSP/shrinkage LDA, and band-power/shrinkage LDA on identical grouped folds,
with a selection-adjusted permutation test. Install its plotting dependencies
with `python -m pip install -r requirements-eeg-analysis.txt`. Collection can
optionally retain pre-cue rest with `--baseline-seconds 2 --rest-seconds 3`.

The ROS 2 navigation packages implement cone perception and trajectory
following. The EEG CLI can publish a candidate on `/bci/destination_candidate`
(`std_msgs/msg/String`, `left` or `right`). In EEG mode the controller uses
the candidate after operator confirmation.

### Drive around a selected cone

With the TurtleBot camera, camera calibration and odometry running, build the
navigation packages from the repository root and source the overlay in both
terminals. Start with the robot stationary and both cones fully in view.

```bash
colcon build --packages-select perception plannedcntrl
source install/setup.bash
ros2 run perception cone_publisher
```

In the second terminal choose the cone as seen from the robot:

```bash
source install/setup.bash
ros2 run plannedcntrl turtlebot_control --ros-args -p cone_side:=left
```

Use `cone_side:=right` for the opposite cone. The controller waits for ten
consecutive observations containing exactly two forward cones, plans past the
outside of the chosen cone, then returns to its lateral position beyond it.
Both cones are included in the clearance check. The controller waits if the
approach is too close or the computed path has insufficient clearance.
The run uses the initial snapshot. To take a fresh snapshot with the same
choice, call `ros2 service call /replan std_srvs/srv/Trigger "{}"` in the
default namespace. Omitting `cone_side` selects the original six-foot goal.

### Drive to an EEG-selected cone

With camera perception and odometry running as above, launch the controller:

```bash
ros2 run plannedcntrl turtlebot_control --ros-args -p cone_side:=eeg
```

Use `--ros` with the EEG `predict` command to deliver its candidate, or
inject one from another terminal for an integration test:

```bash
ros2 topic pub --once /bci/destination_candidate std_msgs/msg/String "{data: left}"
```

Check the proposed side in the controller log. Confirm within 15 seconds:

```bash
ros2 service call /confirm_eeg std_srvs/srv/Trigger "{}"
```

Confirmation starts a fresh cone snapshot. The controller has 10 seconds
to collect ten consecutive valid pairs and find a feasible route. It then
drives around the confirmed cone using the existing planner. Use
`ros2 service call /replan std_srvs/srv/Trigger "{}"` to reject a candidate
or stop a run. Arrival, timeout, or cancellation returns the controller to
waiting for a new EEG candidate. Service paths above use the default namespace.

To drive automatically when the predictor publishes a candidate, start the
controller once with the following command:

```bash
ros2 run plannedcntrl turtlebot_control --ros-args -p cone_side:=eeg -p eeg_auto_confirm:=true
```

Then run the usual EEG prediction command with `--ros` once per drive.
With this setting, any valid left/right message on the candidate topic starts
cone acquisition while idle. The predictor applies the score and consecutive
window settings before publishing. Use `/replan` to cancel.
