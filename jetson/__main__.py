"""Jetson CLI for passive motion capture and SysID recording."""
import argparse
import importlib
import ipaddress
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from .session import configuration, new_log, prepare
from .mlcs.data_logger import DataLogger


def doctor(site, vehicle):
    print('차량', vehicle['geometry'], vehicle['mass'], 'kg')
    print('구독 토픽', site['topics'])
    missing = []
    for name in ('rclpy', 'geometry_msgs.msg', 'ackermann_msgs.msg', 'std_msgs.msg',
                 'vesc_msgs.msg'):
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        print('ROS 환경 또는 패키지 확인:', ', '.join(missing))
    else:
        importlib.import_module('.runtime', __package__)
        importlib.import_module('.mlcs.mocap_calibrate', __package__)
        print('수집기 및 보정 모듈 로드 성공')
    try:
        from ament_index_python.packages import get_package_share_directory
        print('NatNet', get_package_share_directory('natnet_ros2'))
    except (ImportError, LookupError):
        print('natnet_ros2 미발견. 외부에서 pose를 공급한다면 생략 가능합니다.')
    return int(bool(missing))


def demo(site, car):
    """Exercise file formats, origin conversion and 100 Hz circular motion without ROS."""
    with tempfile.TemporaryDirectory() as folder:
        wheelbase = car['geometry']['wheelbase']
        cfg = dict(site, output_dir=folder, marker_verified=True, erpm_per_mps=4000.,
                   erpm_offset=0., marker_to_rear=dict(offset_x=-wheelbase, offset_y=0., yaw_offset=0.))
        path = new_log(cfg, car, demo=True)
        with path.open('x', newline='', encoding='utf8') as f:
            log = DataLogger(f, cfg)
            for i in range(500):
                t = i / 100
                c, s = math.cos(t), math.sin(t)
                log.receive('cmd', t, 1., .3)
                log.receive('vesc', t, 4000., 1., 2., .3, 12.)
                log.receive('servo', t, .5)
                log.pose(t, t, (s+wheelbase*c, 1-c+wheelbase*s, 0., 0., 0., math.sin(t/2), math.cos(t/2)))
        import csv
        with prepare(path).open(encoding='utf8') as f:
            rows = list(csv.DictReader(f))
        lr = car['geometry']['lr']
        if len(rows) < 460 or any(abs(float(row['v_x']) - 1) > .01 or
                                  abs(float(row['v_y']) - lr) > .001 or
                                  abs(float(row['r']) - 1) > .001 for row in rows):
            raise ValueError('가상 원선회 변환 검증 실패')
        print(f'가상 원선회 통과. 원본 {log.rows}행, 무게중심 변환 {len(rows)}행. ROS 통신은 별도 점검.')


def main():
    parser = argparse.ArgumentParser(description='F1TENTH 모션캡처 · SysID')
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('doctor', help='차량, 토픽, ROS 패키지 확인')
    sub.add_parser('demo', help='ROS 없이 가상 원선회 기록과 전처리 검사')
    sub.add_parser('probe', help='실제 토픽을 5초간 구독해 수신 건수 확인')
    sub.add_parser('record', help='기존 구동 노드의 입력 및 모션캡처 기록')
    nat = sub.add_parser('natnet', help='별도 터미널에서 NatNet unicast 수신')
    nat.add_argument('server', type=ipaddress.IPv4Address, help='Motive PC IP')
    nat.add_argument('client', type=ipaddress.IPv4Address, help='젯슨 IP')
    sub.add_parser('calibrate', help='마커 방향, 위치 보정').add_argument(
        'mode', choices=['straight', 'spin'])
    sub.add_parser('prepare', help='원본 CSV와 동명 JSON을 무게중심 기준으로 변환').add_argument(
        'csv', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        print(prepare(args.csv))
        return
    if args.action == 'natnet':
        return subprocess.call(['ros2', 'launch', 'natnet_ros2', 'natnet_ros2.launch.py',
                                f'serverIP:={args.server}', f'clientIP:={args.client}',
                                'serverType:=unicast', 'pub_rigid_body:=true', 'activate:=true'])
    site, car = configuration()
    if args.action == 'demo':
        return demo(site, car)
    if not site['marker_verified']:
        print('마커 → 뒤축 보정 미확인. site.local.yaml과 실제 피벗을 확인하세요.')
    if site['erpm_per_mps'] is None:
        print('ERPM 환산 미설정. 원시 ERPM을 보존하고 ws_mps는 비워 둡니다.')
    if args.action == 'doctor':
        return doctor(site, car)
    if args.action == 'calibrate':
        from .mlcs.mocap_calibrate import main as calibrate
        return calibrate(['--ros-args', '-p', 'mode:=' + args.mode,
                          '-p', 'mocap_topic:=' + site['topics']['pose'],
                          '-p', 'yaw_offset:=' + str(float(site['marker_to_rear']['yaw_offset']))])
    from .runtime import run
    return run(site, car, probe=args.action == 'probe')


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ImportError, OSError, ValueError, KeyError) as error:
        sys.exit(f'실행 실패: {error}')
    except KeyboardInterrupt:
        sys.exit(130)
