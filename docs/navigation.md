# TurtleBot navigation and ROS 2 integration

[Documentation index](README.md) · [Live EEG demo](live_demo.md)

The EEG model proposes a destination, while the controller uses robot-relative
cone locations to plan its route. LEFT and RIGHT refer to cones as seen by the
robot at the beginning of a run. The system uses a cone snapshot and estimates
positions from the camera and calibration. The Bézier planner checks clearance
against both cones and the control node follows the chosen trajectory at 20 Hz.

## Connect to the Linux ROS 2 host

If using a separate robot computer, connect from the Mac terminal:

```bash
ssh USERNAME@ROS_HOST
```

Replace `USERNAME` with your lab computer account and `ROS_HOST` with the
hostname or IP address provided by your team. SSH opens a remote terminal;
it does not by itself transport EEG samples or ROS topics. For distributed
inference, make sure the Linux host can discover the Mac's LSL outlet
and use the lab's configured ROS domain. Run the GUI on the acquisition Mac.

## Build and run the navigation stack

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

## EEG-to-ROS interface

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
