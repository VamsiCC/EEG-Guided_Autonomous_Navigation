#!/usr/bin/env python3

import math
import time

import numpy as np
import rclpy
import tf2_ros
import transforms3d.euler as euler
from geometry_msgs.msg import PoseArray, Twist
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

from plannedcntrl.trajectory import ordered_cone_pair, plan_trajectory, sample_trajectory

OFFSET_L = 0.10
GOAL_TOL = 0.05
MAX_LINEAR = 0.22
MAX_ANGULAR = 2.0
CONTROL_PERIOD = 0.05
EEG_CONFIRM_TIMEOUT = 15.0
EEG_ACQUISITION_TIMEOUT = 10.0
EEG_GOAL_SETTLE_TIMEOUT = 5.0

# Plan once: the cones leave the camera's view as soon as the robot turns.
SNAPSHOT_FRAMES = 10
CLUSTER_RADIUS = 0.25
MIN_SIGHTING_FRACTION = 0.5


class TurtleBotController(Node):
    def __init__(self):
        super().__init__('turtlebot_controller')

        self.declare_parameter('path_mode', 'bezier')   # 'straight' or 'bezier'
        self.declare_parameter('cone_side', 'auto')
        side = self.get_parameter('cone_side').value
        if side not in ('auto', 'left', 'right', 'eeg'):
            raise ValueError('cone_side must be auto, left, right or eeg')
        self.eeg_mode = side == 'eeg'
        self.cone_side = side if side in ('left', 'right') else None
        self.eeg_candidate = None
        self.eeg_deadline = None
        self.declare_parameter('k1', 1.0)
        self.declare_parameter('k2', 1.0)
        self.declare_parameter('offset_l', OFFSET_L)

        self.path_mode = self.get_parameter('path_mode').value
        self.k1 = self.get_parameter('k1').value        # TUNE THESE
        self.k2 = self.get_parameter('k2').value
        self.offset_l = self.get_parameter('offset_l').value

        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.create_subscription(PoseArray, '/cones', self.planning_callback, 10)
        self.create_service(Trigger, 'replan', self.replan_callback)
        if self.eeg_mode:
            self.eeg_auto_confirm = self.declare_parameter("eeg_auto_confirm", False).value
            if self.eeg_auto_confirm:
                self.get_logger().info("Automatic EEG confirmation enabled.")
            self.create_subscription(String, '/bci/destination_candidate',
                                     self.eeg_candidate_callback, 1)
            self.create_service(Trigger, 'confirm_eeg', self.confirm_eeg_callback)
            self.get_logger().info('Waiting for an EEG destination candidate.')
        self.timer = self.create_timer(CONTROL_PERIOD, self.control_loop)

        self.trajectory = None
        self.t_start = None
        self.planned = False
        self.snapshot = []

        self.get_logger().info(
            f'TurtleBot controller initialized: mode={self.path_mode}, '
            f'k=[{self.k1}, {self.k2}], l={self.offset_l}'
        )

    def expire_eeg_selection(self):
        if self.eeg_deadline is None or time.monotonic() < self.eeg_deadline:
            return
        reason = ('Cone acquisition timed out' if self.cone_side
                  else 'EEG confirmation timed out')
        self.reset_eeg_run(reason)

    def eeg_candidate_callback(self, msg):
        self.expire_eeg_selection()
        if self.eeg_candidate is not None or self.cone_side is not None:
            return
        if msg.data not in ('left', 'right'):
            self.get_logger().warn(f'Ignoring invalid EEG candidate: {msg.data!r}')
            return
        if self.eeg_auto_confirm:
            self.start_eeg_acquisition(msg.data)
            return
        self.eeg_candidate = msg.data
        self.eeg_deadline = time.monotonic() + EEG_CONFIRM_TIMEOUT
        self.get_logger().info(
            f'EEG proposed {msg.data}. Call /confirm_eeg within '
            f'{EEG_CONFIRM_TIMEOUT:g}s to drive, or /replan to reject.'
        )

    def confirm_eeg_callback(self, request, response):
        self.expire_eeg_selection()
        if self.eeg_candidate is None:
            response.message = 'No pending EEG candidate to confirm.'
            return response
        response.message = self.start_eeg_acquisition(self.eeg_candidate)
        response.success = True
        return response

    def start_eeg_acquisition(self, side):
        self.cone_side = side
        self.eeg_candidate = None
        self.snapshot.clear()
        self.eeg_deadline = time.monotonic() + EEG_ACQUISITION_TIMEOUT
        message = (
            f'Confirmed {self.cone_side}. Collecting {SNAPSHOT_FRAMES} cone frames.'
        )
        self.get_logger().info(message)
        return message

    def reset_eeg_run(self, reason):
        self.pub.publish(Twist())
        self.trajectory = None
        self.t_start = None
        self.snapshot.clear()
        self.planned = False
        self.eeg_candidate = None
        self.cone_side = None
        self.eeg_deadline = None
        self.get_logger().info(f'{reason}. Waiting for a new EEG candidate.')

    def robot_pose(self):
        """(x, y, theta) in odom, or None if tf is not up yet."""
        try:
            trans = self.tf_buffer.lookup_transform(
                'odom', 'base_link', rclpy.time.Time()
            )
        except tf2_ros.TransformException:
            return None
        q = trans.transform.rotation
        return (
            trans.transform.translation.x,
            trans.transform.translation.y,
            euler.quat2euler([q.w, q.x, q.y, q.z])[2],
        )

    def control_loop(self):
        self.expire_eeg_selection()
        if not self.trajectory:
            return

        pose = self.robot_pose()
        if pose is None:
            if self.eeg_mode:
                self.reset_eeg_run('Odometry transform unavailable during drive')
            return
        x, y, theta = pose

        elapsed = (self.get_clock().now() - self.t_start).nanoseconds * 1e-9
        xd, yd, xd_dot, yd_dot, finished = sample_trajectory(
            self.trajectory, elapsed
        )

        a = x + self.offset_l * math.cos(theta)
        b = y + self.offset_l * math.sin(theta)

        ex, ey = xd - a, yd - b

        if finished and math.hypot(ex, ey) < GOAL_TOL:
            if self.eeg_mode:
                self.reset_eeg_run('Goal reached')
                return
            self.trajectory = None
            self.pub.publish(Twist())
            self.get_logger().info(
                'Goal reached. Call the replan service to go again: '
                'ros2 service call /replan '
                'std_srvs/srv/Trigger'
            )
            return

        if self.eeg_mode and elapsed > self.trajectory[-1][0] + EEG_GOAL_SETTLE_TIMEOUT:
            self.reset_eeg_run('Goal tracking timed out')
            return

        ux = xd_dot + self.k1 * ex
        uy = yd_dot + self.k2 * ey

        control_cmd = Twist()
        control_cmd.linear.x = math.cos(theta) * ux + math.sin(theta) * uy
        control_cmd.angular.z = (
            -math.sin(theta) * ux + math.cos(theta) * uy
        ) / self.offset_l

        control_cmd.linear.x = float(
            np.clip(control_cmd.linear.x, -MAX_LINEAR, MAX_LINEAR)
        )
        control_cmd.angular.z = float(
            np.clip(control_cmd.angular.z, -MAX_ANGULAR, MAX_ANGULAR)
        )
        self.pub.publish(control_cmd)

    def planning_callback(self, msg: PoseArray):
        self.expire_eeg_selection()
        if self.planned or (self.eeg_mode and self.cone_side is None):
            return

        points = [(p.position.x, p.position.y) for p in msg.poses]
        if self.cone_side:
            points = ordered_cone_pair(points)
            if points is None:
                self.snapshot.clear()
                return
        self.snapshot.append(points)
        self.snapshot = self.snapshot[-SNAPSHOT_FRAMES:]
        if len(self.snapshot) < SNAPSHOT_FRAMES:
            return

        pose = self.robot_pose()
        if pose is None:
            self.get_logger().warn('TF not ready; retrying')
            return
        if self.cone_side:
            obstacles = np.median(self.snapshot, axis=0).tolist()
        else:
            obstacles = self._consolidate(self.snapshot)
        try:
            self.trajectory = plan_trajectory(
                obstacles, pose, mode=self.path_mode, plot=False,
                cone_side=self.cone_side, tracking_offset=self.offset_l,
            )
        except ValueError as exc:
            self.get_logger().warn(f'Waiting for a feasible cone route: {exc}',
                                   throttle_duration_sec=5.0)
            self.snapshot.clear()
            return
        self.planned = True
        self.eeg_deadline = None
        self.t_start = self.get_clock().now()
        self.get_logger().info(
            f'Trajectory: {len(self.trajectory)} points, '
            f'{self.trajectory[-1][0]:.1f}s'
        )

    def replan_callback(self, request, response):
        """Re-arm manual planning or cancel the EEG selection or drive."""
        if self.eeg_mode:
            self.reset_eeg_run('EEG run canceled')
            response.success = True
            response.message = 'Waiting for a new EEG candidate.'
            return response
        self.pub.publish(Twist())
        self.trajectory = None
        self.t_start = None
        self.snapshot = []
        self.planned = False
        self.get_logger().info('Re-arming: collecting cone frames again.')
        response.success = True
        response.message = f'collecting {SNAPSHOT_FRAMES} frames, mode={self.path_mode}'
        return response

    @staticmethod
    def _consolidate(frames):
        """Median cone positions across frames, dropping anything that
        appeared in fewer than half of them."""
        clusters = []
        for frame in frames:
            for point in frame:
                for cluster in clusters:
                    centre = np.mean(cluster, axis=0)
                    if np.linalg.norm(np.array(point) - centre) < CLUSTER_RADIUS:
                        cluster.append(point)
                        break
                else:
                    clusters.append([point])

        needed = max(1, int(len(frames) * MIN_SIGHTING_FRACTION))
        return [
            tuple(np.median(np.array(cluster), axis=0))
            for cluster in clusters if len(cluster) >= needed
        ]


def main(args=None):
    rclpy.init(args=args)
    node = TurtleBotController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
