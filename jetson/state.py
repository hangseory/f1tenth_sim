"""Live rear-axle state from motion capture. Subscribes only, publishes nothing."""
import math
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import PoseStamped

from .mlcs.mocap_bridge import RearPose


def run(site, topic=None, period=0.1):
    topic = topic or site['topics']['pose']
    offset = site['marker_to_rear']
    rear = RearPose(offset['offset_x'], offset['offset_y'], offset['yaw_offset'])
    rclpy.init(args=[])
    node = Node('f1tenth_mocap_state')
    last, latest, count = None, None, 0

    def receive(m):
        nonlocal last, latest, count
        p, q = m.pose.position, m.pose.orientation
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        state, _, valid = rear.update(stamp, 0. if last is None else stamp - last,
                                      (p.x, p.y, p.z, q.x, q.y, q.z, q.w))
        last, latest, count = stamp, (state, p.z, valid), count + 1

    node.create_subscription(PoseStamped, topic, receive,
                             QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT))
    print(f'{topic} 수신 대기. 위치 m, 각도 deg, 속도 m/s, 요레이트 rad/s. Ctrl+C로 종료', flush=True)
    start = time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=period)
            elapsed = time.monotonic() - start
            if elapsed < (period if count else 1.):
                continue
            if not count:
                print('수신 없음. natnet 수신기, 강체 이름, ROS_DOMAIN_ID를 확인하세요.', flush=True)
            else:
                (x, y, yaw, vx, vy, r), z, valid = latest
                line = f'{count/elapsed:5.0f} Hz '
                if yaw is None:
                    line += '비정상 자세'
                else:
                    line += f'x {x:+7.3f} y {y:+7.3f} z {z:+6.3f} yaw {math.degrees(yaw):+7.1f}'
                if vx is not None:
                    line += f' | vx {vx:+6.2f} vy {vy:+6.2f} r {r:+6.2f}'
                print(line + (' | 추적 정상' if valid else ' | 추적 불량 (가림·정지 프레임·튐)'), flush=True)
            start, count = time.monotonic(), 0
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0
