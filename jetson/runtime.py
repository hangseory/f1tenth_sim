"""ROS 2 subscribers only. Vehicle bringup and command arbitration belong to the car."""
import time
from contextlib import ExitStack

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import PoseStamped
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Float64
from vesc_msgs.msg import VescStateStamped

from .mlcs.data_logger import DataLogger
from .session import new_log


def run(site, vehicle, probe=False, tag=None):
    rclpy.init(args=[])
    node = Node('f1tenth_sysid')
    topics = site['topics']
    counts = dict.fromkeys(topics, 0)
    qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT)
    last = time.monotonic()
    last_rows = last_complete = 0

    def recv_time():
        return node.get_clock().now().nanoseconds * 1e-9

    def pose(m):
        p, q = m.pose.position, m.pose.orientation
        stamp = m.header.stamp
        logger.pose(stamp.sec + stamp.nanosec * 1e-9, recv_time(),
                    (p.x, p.y, p.z, q.x, q.y, q.z, q.w))

    def cmd(m):
        logger.receive('cmd', recv_time(), m.drive.speed, m.drive.steering_angle)

    def vesc(m):
        s = m.state
        logger.receive('vesc', recv_time(), s.speed, getattr(s, 'avg_iq', None),
                       s.current_motor, s.duty_cycle, s.voltage_input)

    def servo(m):
        logger.receive('servo', recv_time(), m.data)

    def subscribe(name, msg_type, on_message):
        def callback(msg):
            counts[name] += 1
            if not probe:
                on_message(msg)
        node.create_subscription(msg_type, topics[name], callback, qos)

    try:
        with ExitStack() as stack:
            if not probe:
                path = new_log(site, vehicle, tag=tag)
                stream = stack.enter_context(path.open('x', encoding='utf8', newline=''))
                logger = DataLogger(stream, site)
                print('기록 중', path, flush=True)
            subscribe('pose', PoseStamped, pose)
            subscribe('cmd', AckermannDriveStamped, cmd)
            subscribe('vesc', VescStateStamped, vesc)
            subscribe('servo', Float64, servo)
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.2)
                if time.monotonic() - last < (5 if probe else 2):
                    continue
                if probe:
                    for key, value in counts.items():
                        print(f'{key:5s} {topics[key]}  {value}건')
                    if not counts['pose']:
                        print('모션캡처 연결 전에는 pose 0건이 정상입니다.')
                    return 0 if counts['cmd'] and counts['vesc'] else 1
                last = time.monotonic()
                stream.flush()
                print(f'누적 {logger.rows}행 / 유효 pose+명령+ERPM {logger.complete}행 / '
                      f'시각 역전·중복 {logger.rejected}행', flush=True)
                if logger.rows == last_rows:
                    print('기록 정지: pose 토픽과 타임스탬프를 확인하세요.', flush=True)
                elif logger.complete == last_complete:
                    print('유효 행 없음: 추적 품질, 명령, VESC 토픽을 확인하세요.', flush=True)
                last_rows, last_complete = logger.rows, logger.complete
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if not probe:
        print(f'저장 완료 {path} ({logger.rows}행, 유효 {logger.complete}행)')
        return 0 if logger.complete else 1
    return 1
