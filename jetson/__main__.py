"""Jetson CLI for passive motion capture and SysID recording."""
import argparse
import importlib
import ipaddress
import math
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

from .session import configuration, new_log, prepare
from .mlcs.data_logger import DataLogger
from .steps import TAGS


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


def local_address(server):
    """Address of the interface that routes to the Motive PC (no packet is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect((str(server), 1510))
        return s.getsockname()[0]


def main():
    parser = argparse.ArgumentParser(description='F1TENTH 모션캡처 · SysID')
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('doctor', help='차량, 토픽, ROS 패키지 확인')
    sub.add_parser('demo', help='ROS 없이 가상 원선회 기록과 전처리 검사')
    sub.add_parser('probe', help='실제 토픽을 5초간 구독해 수신 건수 확인')
    sub.add_parser('record', help='기존 구동 노드의 입력 및 모션캡처 기록').add_argument(
        '--tag', choices=TAGS, help='SysID 단계. fit은 이 표시가 있는 기록만 사용')
    sub.add_parser('panel', help='노트북 브라우저용 SysID 제어판').add_argument(
        '--port', type=int, default=8770)
    sub.add_parser('fit', help='기록으로 1호차 동정').add_argument(
        '--rear-slip-fix', action='store_true', help='뒷바퀴 슬립식에 lf 대신 lr 사용')
    app = sub.add_parser('apply', help='동정 결과를 시뮬레이터 car1로 설치')
    app.add_argument('folder', nargs='?', help='fit_* 폴더. 생략하면 최신')
    app.add_argument('--force', action='store_true', help='검증 손실이 줄지 않아도 적용')
    sub.add_parser('state', help='모션캡처 위치, yaw, 속도 실시간 표시').add_argument(
        '--topic', help='강체 토픽. 생략하면 설정의 pose')
    nat = sub.add_parser('natnet', help='별도 터미널에서 NatNet unicast 수신')
    nat.add_argument('server', type=ipaddress.IPv4Address, nargs='?', help='Motive PC IP. 생략하면 설정의 motive_ip')
    nat.add_argument('client', type=ipaddress.IPv4Address, nargs='?', help='젯슨 IP. 생략하면 자동')
    sub.add_parser('calibrate', help='마커 방향, 위치 보정').add_argument(
        'mode', choices=['straight', 'spin'])
    sub.add_parser('prepare', help='원본 CSV와 동명 JSON을 무게중심 기준으로 변환').add_argument(
        'csv', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        print(prepare(args.csv))
        return
    site, car = configuration()
    if args.action == 'natnet':
        server = args.server or site.get('motive_ip')
        if not server:
            raise ValueError('Motive PC IP를 인자로 주거나 site.local.yaml의 motive_ip에 적으세요')
        args.server, args.client = server, args.client or local_address(server)
        return subprocess.call(['ros2', 'launch', 'natnet_ros2', 'natnet_ros2.launch.py',
                                f'serverIP:={args.server}', f'clientIP:={args.client}',
                                'serverType:=unicast', 'pub_rigid_body:=true', 'activate:=true'])
    if args.action == 'demo':
        return demo(site, car)
    if args.action == 'fit':
        from .sysid import fit_command
        fit_command(site, args.rear_slip_fix)
        return
    if args.action == 'apply':
        from .sysid import apply_command
        apply_command(site, args.folder, args.force)
        return
    if args.action == 'panel':
        from .panel import serve
        return serve(site, car, args.port)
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
    if args.action == 'state':
        from .state import run as show_state
        return show_state(site, args.topic)
    from .runtime import run
    return run(site, car, probe=args.action == 'probe', tag=getattr(args, 'tag', None))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ImportError, OSError, ValueError, KeyError) as error:
        sys.exit(f'실행 실패: {error}')
    except KeyboardInterrupt:
        sys.exit(130)
