# BrainNav hand-drive backup

Use a webcam and one hand to drive the EE106A TurtleBot manually. The gesture
uses a thumb–index pinch as the hold-to-drive control, inspired by the
[EE106A drone hand-control project](https://github.com/waihankan/106AProject_Drone/blob/62a15e8/vision/hand_gesture.py).
The camera preview shows the requested motion. The ROS bridge decides whether
that motion can be sent to the base.

| Input | Behavior |
| --- | --- |
| Press Space with the camera window focused | Enable or disable hand input. Start with fingers apart. |
| Pinch thumb and index for a quarter second | Set the current hand position and apparent size as neutral. |
| Move a held pinch left or right | Turn toward that side in the mirrored preview. |
| Move a held pinch toward or away from the camera | Drive forward or reverse. Keep the palm roughly facing the camera. |
| Release, leave the frame, or show a second hand | Stop. Show one unpinched hand before trying again. |
| Press Esc or Q | Exit and close the camera link. |

The larger of the steering and drive inputs takes priority. Returning to the
neutral position stops the command. The bridge caps the requested speed at
0.12 m/s and 0.65 rad/s, checks for a recent lidar scan, and checks clearance
in the direction of travel or around the base for turns. If the bridge blocks
motion, release the pinch and check the reason in its terminal before trying
again. The lidar guard assumes a centered, level scanner with forward at zero
radians and 360° coverage for turning.

## Preview on the Windows laptop

Run the preview from the BrainNav repo in Git Bash.

```bash
cd ~/berk/EEG-Guided_Autonomous_Navigation
./.venv-hand/Scripts/python.exe -m src.hand_drive
```

On a fresh Windows checkout, set up the camera dependencies and the local
[MediaPipe Hand Landmarker model](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)
first:

```bash
py -3.12 -m venv .venv-hand
./.venv-hand/Scripts/python.exe -m pip install -r requirements-hand-drive.txt
mkdir -p models/hand_drive
curl --fail --location "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" --output models/hand_drive/hand_landmarker.task
```

On a supported Linux camera host, use `python3 -m venv .venv-hand` and
`./.venv-hand/bin/python` for the camera commands. Use `--camera 1` if the
intended webcam is the second camera. The camera processes frames locally.

## Connect to the class TurtleBot

1. On a Linux ROS 2 host that can see the class robot, use the course bringup
   and the assigned ROS domain. Confirm the robot's exact velocity and scan
   topics while stationary. Keep only the hand-drive bridge as the velocity
   publisher during this mode. Use the robot's namespace when applicable.

   ```bash
   ros2 topic list -t
   ros2 topic info /cmd_vel --verbose
   ros2 topic hz /scan
   ```

   Lab 8's controller publishes `geometry_msgs/msg/Twist` on `/cmd_vel`.
   Use `--stamped` if bringup instead exposes a
   `geometry_msgs/msg/TwistStamped` subscriber, as on the default
   [TurtleBot3 Jazzy bringup](https://emanual.robotis.com/docs/en/platform/turtlebot3/bringup/).
   The scanner must publish `sensor_msgs/msg/LaserScan` with valid timestamps.
   Press Ctrl+C after checking that scans are arriving.

2. With the robot secured for a wheels-off-ground check, run the bridge from
   the BrainNav repo on that host. For this laptop's WSL checkout the repo is
   at `/mnt/c/Users/thetp/berk/EEG-Guided_Autonomous_Navigation`. Source the
   ROS installation that matches the course. The following uses this
   laptop's Jazzy installation and example topic names:

   ```bash
   source /opt/ros/jazzy/setup.bash
   python3 -m src.hand_drive.ros_bridge --enable-motion \
     --cmd-topic /cmd_vel --scan-topic /scan
   ```

   The camera link listens on localhost TCP port 10680. The Windows camera
   can connect to a WSL bridge through localhost forwarding. If WSL cannot see
   the robot's ROS topics, run the bridge on the course ROS host. With existing
   SSH access to that host, forward the localhost camera connection from the
   Windows laptop:

   ```bash
   ssh -o ExitOnForwardFailure=yes -N -L 10680:127.0.0.1:10680 user@course-ros-host
   ```

3. Start the Windows camera in link mode from the repo in Git Bash. Press
   Space in the camera window, show an open hand, and check for
   `Ready for a new pinch` in the bridge terminal.

   ```bash
   ./.venv-hand/Scripts/python.exe -m src.hand_drive --send
   ```

   Check forward, reverse, both turns, and immediate stop on release. Then
   check that closing the camera window stops the base and that a nearby
   obstacle in the scanner's view blocks translation. The scanner guard
   handles obstacles in the scan plane. Confirm the base's own command
   timeout, since a stopped ROS process or disconnected ROS network cannot
   send a final command. Move to an open floor area at the tested settings
   after the wheels-off-ground checks pass.
