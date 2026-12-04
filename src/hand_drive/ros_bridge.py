"""Publish guarded hand-drive requests to a ROS 2 TurtleBot velocity topic."""

import argparse
import math
import time

from .control import MAX_ANGULAR, MAX_LINEAR, STOP
from .link import HOST, PORT, MotionReceiver


SCAN_AGE = 0.40
CONTROL_PERIOD = 0.05
DRIVE_CLEARANCE = 0.42  # m from the centered, forward-aligned lidar
TURN_CLEARANCE = 0.32


def sector_clear(scan, motion):
    """Require lidar coverage in every bin of the intended motion sector."""
    if motion.turn:
        center, half_width, bins, clearance = 0.0, math.pi, 24, TURN_CLEARANCE
    else:
        center = 0.0 if motion.forward > 0 else math.pi
        half_width, bins, clearance = math.pi / 6, 6, DRIVE_CLEARANCE
    if not (math.isfinite(scan.angle_min) and 0 < scan.angle_increment <= 2 * half_width / bins
            and 0 <= scan.range_min < clearance <= scan.range_max < math.inf):
        return False
    covered = set()
    for index, distance in enumerate(scan.ranges):
        angle = scan.angle_min + index * scan.angle_increment
        relative = math.remainder(angle - center, math.tau)
        if abs(relative) > half_width:
            continue
        if distance < clearance:
            return False
        if distance == math.inf or distance <= scan.range_max:
            covered.add(min(bins - 1, int((relative + half_width) * bins / (2 * half_width))))
    return len(covered) == bins


def run_bridge(args):
    import rclpy
    from geometry_msgs.msg import Twist, TwistStamped
    from rclpy.duration import Duration
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import LaserScan

    class Bridge(Node):
        def __init__(self, receiver):
            super().__init__("brainnav_hand_drive")
            self.receiver = receiver
            qos = QoSProfile(depth=1, lifespan=Duration(seconds=SCAN_AGE))
            self.publisher = self.create_publisher(TwistStamped if args.stamped else Twist,
                                                   args.cmd_topic, qos)
            self.create_subscription(LaserScan, args.scan_topic, self.receive_scan,
                                     QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
            self.scan = None
            self.scan_received_at = float("-inf")
            self.armed = False
            self.moving = False
            self.status = None
            self.create_timer(CONTROL_PERIOD, self.tick)
            self.get_logger().info(f"Camera link {HOST}:{args.port}; drive topic {args.cmd_topic}")

        def receive_scan(self, scan):
            self.scan = scan
            self.scan_received_at = time.monotonic()

        def fresh_scan(self, now):
            if self.scan is None or now - self.scan_received_at >= SCAN_AGE:
                return False
            stamp = self.scan.header.stamp
            age = self.get_clock().now().nanoseconds - (stamp.sec * 10**9 + stamp.nanosec)
            return -100_000_000 <= age < SCAN_AGE * 10**9

        def publish(self, motion):
            command = Twist()
            command.linear.x = motion.forward * MAX_LINEAR
            command.angular.z = motion.turn * MAX_ANGULAR
            if args.stamped:
                stamped = TwistStamped()
                stamped.header.stamp = self.get_clock().now().to_msg()
                stamped.twist = command
                self.publisher.publish(stamped)
            else:
                self.publisher.publish(command)
            self.moving = bool(motion.forward or motion.turn)

        def stop(self, reason, publish_idle=True):
            self.armed = False
            if publish_idle or self.moving:
                self.publish(STOP)
            if reason != self.status:
                self.get_logger().info(reason)
                self.status = reason

        def tick(self):
            now = time.monotonic()
            motion = self.receiver.read(now)
            if self.count_publishers(args.cmd_topic) != 1 or not self.publisher.get_subscription_count():
                self.stop("Waiting for a sole velocity publisher and a matching subscriber", False)
            elif motion is None:
                self.stop("Waiting for camera input")
            elif not self.fresh_scan(now):
                self.stop("Waiting for a fresh lidar scan")
            elif motion.released:
                if not self.armed:
                    self.get_logger().info("Ready for a new pinch")
                self.armed = True
                self.status = None
                self.publish(STOP)
            elif not self.armed:
                self.stop("Open your hand to re-arm")
            elif (motion.forward or motion.turn) and not sector_clear(self.scan, motion):
                self.stop("Motion blocked by lidar clearance or incomplete scan coverage")
            else:
                self.publish(motion)

    receiver = MotionReceiver(args.port)
    node = None
    try:
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        node = Bridge(receiver)
        rclpy.spin(node)
    finally:
        receiver.close()
        if node is not None:
            if node.moving and rclpy.ok():
                node.publish(STOP)
                node.publisher.wait_for_all_acked(Duration(seconds=0.2))
            node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmd-topic", required=True, help="Robot's absolute velocity topic")
    parser.add_argument("--scan-topic", required=True, help="Robot's absolute LaserScan topic")
    parser.add_argument("--stamped", action="store_true", help="Publish TwistStamped instead of Twist")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--enable-motion", action="store_true", required=True)
    args = parser.parse_args()
    if not all(topic.startswith("/") for topic in (args.cmd_topic, args.scan_topic)):
        parser.error("Use absolute ROS topics, including the robot namespace if present")
    if args.cmd_topic == args.scan_topic or not 1 <= args.port <= 65535:
        parser.error("Use separate ROS topics and a valid TCP port")
    try:
        run_bridge(args)
    except KeyboardInterrupt:
        pass
    except (ImportError, OSError) as exc:
        parser.exit(1, f"ROS hand-drive bridge: {exc}\n")


if __name__ == "__main__":
    main()
