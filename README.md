# BrainNav

EECS 149 project: select one of two destinations using EEG motor imagery, then
let the navigation system drive the TurtleBot to the selected destination.

The EEG workflow is in [`src/eeg`](src/eeg).

- [EEG setup and data collection](docs/eeg_data_collection.md): hardware wiring,
  OpenBCI GUI/LSL setup, Python commands, recording, troubleshooting, and training.
- [System architecture](docs/architecture.md): project goals, hardware/software,
  model design, data formats, current evidence, and planned robot integration.
- [Detailed EEG implementation guide](docs/eeg_pipeline.md): additional experiment
  and implementation notes.
- [December 17 demo work plan](docs/demo_plan.md): today's recording commands,
  offline analysis, fresh validation, and integration milestones.
- [Webcam hand-drive backup](docs/hand_drive.md) for manual TurtleBot control
  with a thumb–index pinch.
- [December 3 model comparison](docs/eeg_results_2026-12-03.md): results from
  the existing C3/C4 data and what they imply for the next collection.
- [External model review and tests](docs/external_models_review.md): neuromotion,
  EEGDrone, pretrained EEGNet, and arm-project compatibility and measured results.

The default setup is **8-channel Cyton mode** with **binary CSP + logistic
regression**, following the classifier design in OpenBCI's motor imagery
tutorial. It needs participant-specific left/right calibration. Rest trials
measure unwanted selections; they are not a learned class in the binary model.
Each live prediction run is one bounded destination-selection attempt.

```bash
python3 -m src.eeg --help
```

The offline `analyze` command compares binary CSP/logistic regression,
CSP/shrinkage LDA, and band-power/shrinkage LDA on identical grouped folds,
with a selection-adjusted permutation test. Install its plotting dependencies
with `python -m pip install -r requirements-eeg-analysis.txt`. Collection can
optionally retain pre-cue rest with `--baseline-seconds 2 --rest-seconds 3`.

The existing ROS 2 packages in `src/navigation` implement cone perception and
trajectory following. They do not currently consume EEG destination candidates.
The EEG CLI can optionally publish a candidate on `/bci/destination_candidate`
(`std_msgs/msg/String`, `left` or `right`). Mapping a confirmed candidate to
actual destination coordinates remains an integration step.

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

## Live hand gesture control in the lab

Use the workstation webcam facing your hand to send live velocity commands to
the TurtleBot. Run the bridge and camera client on the same workstation, inside
the same ROS distrobox. The steps below use the lab's ROS 2 Humble environment.
For the first test, secure the robot with its wheels off the ground and verify
that releasing the pinch stops the wheels.

### 1. Update the hand-drive branch

On the workstation, from the repository root:

```bash
cd ~/ros_workspaces/EEG-Guided_Autonomous_Navigation
git fetch origin
git switch hand-drive-backup
git pull --ff-only origin hand-drive-backup
```

If Git reports local changes that prevent switching, preserve them with a commit
or stash before retrying.

### 2. Start the TurtleBot over SSH

In a dedicated terminal, replace both instances of `fruitname` with the assigned
robot name, log in with the lab credentials, and leave bringup running:

```bash
ssh fruitname@fruitname
ros2 launch turtlebot3_bringup robot.launch.py
```

If bringup is already running, keep that session open. Stop any existing cone
controller or teleoperation process before starting hand drive. Bringup supplies
the lidar scans used by the bridge.

### 3. Start the bridge on the workstation

From a workstation host terminal, enter the course distrobox. Run
`distrobox list` to find its name if it differs from `ros2`:

```bash
distrobox enter ros2
```

Inside the distrobox:

```bash
cd ~/ros_workspaces/EEG-Guided_Autonomous_Navigation
command -v ros2
ros2 topic info /cmd_vel --verbose
ros2 topic hz /scan
```

Confirm that `ros2` resolves to the course ROS installation, `/cmd_vel` has a
`geometry_msgs/msg/Twist` subscriber from `turtlebot3_node`, and scans arrive.
Before starting the bridge, the velocity publisher count should be zero.
Press Ctrl+C to end the scan-rate check, then run:

```bash
python3 -m src.hand_drive.ros_bridge --enable-motion \
  --cmd-topic /cmd_vel --scan-topic /scan
```

Leave this terminal running. It initially reports `Waiting for camera input`.
Use the robot's exact topic names if they have namespace prefixes.
Both workstation processes must use the lab's assigned ROS domain.
These Python modules run directly from the repository root.

### 4. Set up the workstation webcam once

Open a second workstation terminal, enter the same distrobox, then run:

```bash
cd ~/ros_workspaces/EEG-Guided_Autonomous_Navigation
python3 -m venv .venv-hand
.venv-hand/bin/python -m pip install -r requirements-hand-drive.txt
mkdir -p models/hand_drive
curl -fL 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' \
  -o models/hand_drive/hand_landmarker.task
```

Camera index 2 worked on the tested lab workstation. Confirm that its preview
shows your hand:

```bash
.venv-hand/bin/python -m src.hand_drive --camera 2
```

Press Q to close the preview. If the intended webcam uses another index, replace
`2` in both camera commands. On the tested workstation, index 4 also delivered
frames.

### 5. Send live hand commands

With the bridge still running, launch the client:

```bash
.venv-hand/bin/python -m src.hand_drive --camera 2 --send
```

1. Focus the camera window and press Space to enable input.
2. Show one open hand until the bridge reports `Ready for a new pinch`.
3. Pinch thumb and index together and hold still for a quarter second. This
   captures the neutral hand position and apparent size.
4. Keep pinching while moving your hand to request motion.
5. Release the pinch to stop. Show an open hand before starting a new pinch.

| Gesture while pinching | Requested motion |
| --- | --- |
| Move left or right in the mirrored preview | Turn toward that side |
| Move toward the camera, making the hand appear larger | Forward |
| Move away from the camera, making the hand appear smaller | Reverse |
| Return to the captured neutral position | Stop |
| Release, leave the frame, or show a second hand | Stop and require a new open-hand gesture |
| Press Space | Enable or disable hand input |
| Press Q or Esc | Exit and close the camera connection |

The stronger of the drive and turn inputs takes priority. Requested speeds are
capped at 0.12 m/s and 0.65 rad/s. The bridge requires fresh lidar scans and
clearance for the requested motion. After a blocked motion, release the pinch,
check the reason in the bridge terminal, and rearm with an open hand.
The lidar check covers obstacles visible in its scan plane.
Before floor testing, confirm the robot base's command timeout and stop behavior.

### Troubleshooting

| Symptom | Check |
| --- | --- |
| `ros2: command not found` or missing `/opt/ros/humble/setup.bash` | Enter the course ROS distrobox. The workstation host shell may lack ROS. |
| `Cannot open webcam 0` | Use `--camera 2` or the actual working webcam index. Close other apps using that camera. |
| `Connection refused` | Start the bridge first and keep both processes in the same workstation distrobox. |
| `The ROS bridge disconnected or sent an invalid poll` | Pull the latest hand-drive branch, which connects after the first camera frame. Restart the client and check that the bridge remains running. Frame stalls can also trigger the 0.25-second link timeout. |
| Preview works but wheels stay still | Use `--send`, press Space, and complete the open-hand and pinch sequence. Read the bridge terminal for the blocking condition. |
| Waiting for a sole velocity publisher and a matching subscriber | Stop competing controllers and verify bringup, topic names, message type, and ROS domain. |
| Waiting for a fresh lidar scan | Check `ros2 topic hz /scan` and the robot's bringup session. |
| Motion blocked by lidar clearance or incomplete scan coverage | Release the pinch, check nearby obstacles and scan coverage, then rearm. |

See [the hand-drive guide](docs/hand_drive.md) for Windows camera setup,
SSH forwarding, and the `TwistStamped` option.
