"""Send a confirmed EEG direction to the controller through ROS 2."""

import argparse

import rclpy
from std_srvs.srv import Trigger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('direction', choices=('left', 'right'))
    args = parser.parse_args()
    rclpy.init(args=[])
    node = rclpy.create_node('eeg_confirmed_selection')
    try:
        client = node.create_client(Trigger, f'/bci/select_{args.direction}')
        if not client.wait_for_service(timeout_sec=3.0):
            print('Controller unavailable; start it with cone_side:=bci.')
            return 1
        future = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=4.0)
        if not future.done():
            print('Selection acknowledgement timed out; check controller state.')
            return 1
        response = future.result()
        print(response.message)
        return 0 if response.success else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
