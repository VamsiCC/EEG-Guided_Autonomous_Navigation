#!/usr/bin/env python3

import math

import numpy as np
import rclpy
import tf2_ros
import transforms3d.euler as euler
from geometry_msgs.msg import PoseArray, Twist
from rclpy.node import Node
from std_srvs.srv import Trigger

from plannedcntrl.trajectory import ordered_cone_pair, plan_trajectory, sample_trajectory

OFFSET_L = 0.10
GOAL_TOL = 0.05
MAX_LINEAR = 0.22
MAX_ANGULAR = 2.0
CONTROL_PERIOD = 0.05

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
        if side not in ('auto', 'left', 'right', 'bci'):
            raise ValueError('cone_side must be auto, left, right or bci')
        self.bci_mode = side == 'bci'
        self.cone_side = None if side in ('auto', 'bci') else side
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
        self.timer = self.create_timer(CONTROL_PERIOD, self.control_loop)

        self.trajectory = None
        self.t_start = None
        self.planned = False
        self.snapshot = []

        if self.bci_mode:
            self.create_service(Trigger, '/bci/select_left',
                                lambda req, res: self.select_direction('left', res))
            self.create_service(Trigger, '/bci/select_right',
                                lambda req, res: self.select_direction('right', res))
            self.get_logger().info('Waiting for a confirmed EEG destination.')

        self.get_logger().info(
            f'TurtleBot controller initialized: mode={self.path_mode}, '
            f'k=[{self.k1}, {self.k2}], l={self.offset_l}'
        )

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
        if not self.trajectory:
            return

        pose = self.robot_pose()
        if pose is None:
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
            self.trajectory = None
            self.pub.publish(Twist())
            self.get_logger().info(
                'Goal reached. Call the replan service to go again: '
                'ros2 service call /replan '
                'std_srvs/srv/Trigger'
            )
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
        if self.planned or (self.bci_mode and self.cone_side is None):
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
        self.t_start = self.get_clock().now()
        self.get_logger().info(
            f'Trajectory: {len(self.trajectory)} points, '
            f'{self.trajectory[-1][0]:.1f}s'
        )

    def select_direction(self, side, response):
        """Latch one confirmed destination until the operator rearms."""
        if not self.bci_mode or self.cone_side is not None or self.planned:
            response.success = False
            response.message = 'Selection unavailable; rearm before another destination.'
            return response
        self.cone_side = side
        self.snapshot.clear()
        response.success = True
        response.message = f'Confirmed {side}; collecting cone frames.'
        self.get_logger().info(response.message)
        return response

    def replan_callback(self, request, response):
        """Plan again from wherever the robot is standing now."""
        self.pub.publish(Twist())
        self.trajectory = None
        self.t_start = None
        self.snapshot = []
        self.planned = False
        if self.bci_mode:
            self.cone_side = None
            response.success = True
            response.message = 'Rearmed; waiting for a confirmed EEG destination.'
            self.get_logger().info(response.message)
            return response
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
