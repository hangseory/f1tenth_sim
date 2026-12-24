"""SysID panel server on the Jetson. The laptop opens it through an SSH tunnel.

It never publishes a motion command. Driving is the joystick wired to the Jetson; the panel starts and stops
programs, records, and lowers the joystick node's speed/steering caps for the selected step.
"""
import collections
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64
from vesc_msgs.msg import VescStateStamped

from . import sysid
from .mlcs.mocap_bridge import RearPose
from .session import CAR, HERE
from .steps import BY_ID, HARD_SPEED, STEPS, TAGS

REPO = HERE.parent
RACE = Path(os.environ.get('SYSID_RACE_SH', '~/yax/race.sh')).expanduser()
CELLS = 3
FAULTS = {0: '정상', 1: '과전압', 2: '저전압', 3: '드라이버', 4: '과전류', 5: 'FET 과열', 6: '모터 과열'}
ANSI = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')
MEASURED = dict(total_g=(500, 8000), front_g=(200, 5000), rear_g=(200, 5000), wheelbase_m=(.2, .5),
                friction=(.1, 1.5), I_z=(.005, .5))


class Refuse(Exception):
    """Reason shown to the operator."""


class Rate:
    """Messages per second over the last second."""

    def __init__(self):
        self.t = collections.deque(maxlen=400)

    def hit(self):
        self.t.append(time.monotonic())

    def hz(self):
        now = time.monotonic()
        return sum(now - t < 1 for t in list(self.t))


class Ros:
    def __init__(self, site):
        # 종료 신호에 ROS가 먼저 닫히면 바퀴 정지 여부를 확인할 수 없다
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node('sysid_panel')
        self.lock = threading.Lock()
        self.rate = {k: Rate() for k in ('pose', 'vesc', 'cmd')}
        self.rear = RearPose(**site['marker_to_rear'])
        self.last = None
        self.pose = self.vesc = self.cmd = None
        self.valid = False
        self.trail = collections.deque(maxlen=300)
        self.recent = collections.deque(maxlen=200)
        self.gain = site['erpm_per_mps']
        self.caps = None
        self.blocked = False                   # 트리거 휴지값이 잘못 잡힘. 놓으면 최고 속도가 된다
        qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT)
        t = site['topics']
        self.node.create_subscription(PoseStamped, t['pose'], self._pose, qos)
        self.node.create_subscription(VescStateStamped, t['vesc'], self._vesc, qos)
        self.node.create_subscription(AckermannDriveStamped, t['cmd'], self._cmd, qos)
        self.pub_speed = self.node.create_publisher(Float64, '/slip/speed_limit', 10)
        self.pub_steer = self.node.create_publisher(Float64, '/slip/steer_limit', 10)
        self.node.create_timer(0.2, self._send_caps)
        self.alive = True
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def close(self):
        self.alive = False
        self.thread.join(3)
        self.node.destroy_node()
        rclpy.shutdown()

    def _spin(self):
        executor = SingleThreadedExecutor()
        executor.add_node(self.node)
        while self.alive:
            executor.spin_once(timeout_sec=.2)
        executor.shutdown()

    def _send_caps(self):
        if self.caps:
            steer, speed = self.caps
            # 조이스틱 노드는 0 이하를 무시하므로 모터가 돌지 않는 작은 값을 보낸다
            self.pub_speed.publish(Float64(data=0.05 if self.blocked else float(speed)))
            if steer:
                self.pub_steer.publish(Float64(data=float(steer)))

    def _pose(self, m):
        p, q = m.pose.position, m.pose.orientation
        stamp = m.header.stamp.sec + m.header.stamp.nanosec*1e-9
        with self.lock:
            state, _, self.valid = self.rear.update(stamp, 0. if self.last is None else stamp - self.last,
                                                    (p.x, p.y, p.z, q.x, q.y, q.z, q.w))
            self.last = stamp
            self.rate['pose'].hit()
            self.pose = (*state, p.z)
            if self.valid and state[3] is not None:
                self.recent.append((state[3], state[5]))
                if len(self.rate['pose'].t) % 5 == 0 or not self.trail:
                    if not self.trail or math.dist(self.trail[-1], state[:2]) > .03:
                        self.trail.append((round(state[0], 3), round(state[1], 3)))
            elif not self.valid:
                self.recent.clear()

    def _vesc(self, m):
        s = m.state
        self.rate['vesc'].hit()
        self.vesc = dict(volt=round(s.voltage_input, 2), fault=int(s.fault_code), erpm=round(s.speed),
                         amp=round(s.current_motor, 1))

    def _cmd(self, m):
        self.rate['cmd'].hit()
        self.cmd = dict(speed=round(m.drive.speed, 2), steer=round(m.drive.steering_angle, 3))

    def moving(self):
        """Wheel or command not at rest, using fresh messages only."""
        wheel = self.rate['vesc'].hz() and abs(self.vesc['erpm']) > 300
        return bool(wheel or (self.rate['cmd'].hz() and abs(self.cmd['speed']) > 0.05))

    def snapshot(self):
        with self.lock:
            hz = {k: r.hz() for k, r in self.rate.items()}
            out = dict(hz=hz, valid=bool(self.valid and hz['pose']), moving=self.moving(),
                       vesc=self.vesc if hz['vesc'] else None, cmd=self.cmd if hz['cmd'] else None,
                       trail=list(self.trail), pose=None, turn=None)
            if hz['pose'] and self.pose and self.pose[2] is not None:
                x, y, yaw, vx, vy, r, z = self.pose
                out['pose'] = dict(x=x, y=y, z=z, yaw=math.degrees(yaw), vx=vx, vy=vy, r=r)
            if out['vesc'] and self.gain:
                out['vesc'] = dict(out['vesc'], wheel=round(out['vesc']['erpm']/self.gain, 2),
                                   fault_text=FAULTS.get(out['vesc']['fault'], '오류'),
                                   cell=round(out['vesc']['volt']/CELLS, 2))
            if hz['pose'] and len(self.recent) >= 100:
                v = sum(a for a, _ in self.recent)/len(self.recent)
                r = sum(b for _, b in self.recent)/len(self.recent)
                out['turn'] = dict(v=v, ay=v*r, radius=v/abs(r) if abs(r) > .1 else None)
        return out


class Job:
    """One child process in its own group, stopped with SIGINT so files and nodes close cleanly.

    Output goes through a file, not a pipe: the drive stack must survive a crash of the panel.
    """

    def __init__(self, name, log):
        self.name, self.log = name, log
        self.proc = self.label = None
        self.code = None

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, argv, label, cwd=REPO, env=None):
        if self.running():
            raise Refuse(f'{self.name}이(가) 이미 실행 중입니다')
        self.label, self.code = label, None
        self.log(f'▶ {self.name}: {label}')
        path = Path(tempfile.gettempdir()) / f'sysid_panel_{os.getpid()}_{time.monotonic_ns()}.log'
        with path.open('w') as out:
            self.proc = subprocess.Popen(argv, cwd=cwd, env={**os.environ, 'PYTHONUNBUFFERED': '1', **(env or {})},
                                         stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                         start_new_session=True)
        threading.Thread(target=self._follow, args=(self.proc, path), daemon=True).start()

    def _follow(self, proc, path):
        with path.open(errors='replace') as f:
            part = ''
            while True:
                done = proc.poll() is not None     # 종료를 먼저 보고 남은 줄을 마저 읽는다
                part += f.read()
                *lines, part = part.split('\n')
                for line in lines:
                    if line.strip():
                        self.log(f'[{self.name}] ' + ANSI.sub('', line.rstrip()))
                if done:
                    break
                time.sleep(.2)
        path.unlink(missing_ok=True)
        self.code = proc.returncode
        self.log(f'■ {self.name} 종료 (코드 {self.code})')

    def stop(self, wait=12):
        if not self.running():
            return
        group = self.proc.pid                  # start_new_session: pid == pgid
        for sig, limit in ((signal.SIGINT, wait), (signal.SIGTERM, 4), (signal.SIGKILL, 2)):
            try:
                os.killpg(group, sig)
                self.proc.wait(limit)
                return
            except ProcessLookupError:
                return
            except subprocess.TimeoutExpired:
                continue


class Panel:
    def __init__(self, site, vehicle):
        self.site, self.vehicle = site, vehicle
        self.lines = collections.deque(maxlen=400)
        self.count = 0
        self.lock = threading.Lock()           # 버튼 동작은 한 번에 하나
        self.ros = Ros(site)
        self.jobs = {k: Job(n, self.log) for k, n in
                     (('natnet', '모캡'), ('drive', '구동'), ('record', '기록'), ('fit', '동정'))}
        self.step, self.cond = 'measure', 0
        self.drive_discrete = None
        self.cache = {}
        self.runs = []
        threading.Thread(target=self._scan, daemon=True).start()

    def log(self, line):
        if '트리거 자동 캘리 완료' in line and 'rest=+1' not in line:
            self.ros.blocked = True
            line += '\n⚠ 켤 때 트리거가 눌려 있어 엑셀이 반대로 잡혔습니다. 속도를 막았습니다. 구동을 껐다가 트리거를 놓은 채 다시 켜세요'
        self.count += 1
        self.lines.append((self.count, time.strftime('%H:%M:%S ') + line))

    # ── 기록 목록 ─────────────────────────────────────────────────────
    def _scan(self):
        """Summarise finished recordings off the request thread; re-read only changed files."""
        while True:
            runs = []
            paths = sysid.recordings(self.site)
            if self.jobs['record'].running() and paths:
                paths = paths[:-1]
            for path in paths:
                try:
                    key = path.stat().st_mtime_ns
                    if self.cache.get(path.name, (None,))[0] != key:
                        tag = json.loads(path.with_suffix('.json').read_text(encoding='utf8')).get('tag')
                        info = sysid.summarize(path) if tag else None
                        self.cache[path.name] = key, info
                    info = self.cache[path.name][1]
                except (OSError, ValueError, KeyError, IndexError) as error:
                    info = dict(file=path.name, tag='', error=str(error), valid_s=0, vmax=0, ay95=0, conditions=[])
                    self.cache[path.name] = path.stat().st_mtime_ns if path.exists() else 0, info
                if info:
                    runs.append(info)
            self.runs = runs
            time.sleep(1.5)

    def coverage(self):
        """Seconds of steady driving per (steer, speed) with left/right separated, over circle-type runs."""
        total = {}
        for run in self.runs:
            if run['tag'] in ('circle', 'limit'):
                for c in run['conditions']:
                    key = f"{abs(c['steer']):.2f}/{c['speed']:.1f}/{'L' if c['steer'] > 0 else 'R'}"
                    total[key] = round(total.get(key, 0) + c['sec'], 1)
        return total

    def measured(self):
        path = sysid.measured_file(self.site)
        return json.loads(path.read_text(encoding='utf8')) if path.exists() else {}

    def fits(self):
        out = []
        for path in sorted(Path(self.site['output_dir']).expanduser().glob('fit_*/report.json'))[-5:]:
            v = json.loads(path.read_text(encoding='utf8'))['validation']
            out.append(dict(name=path.parent.name, before=v['before']['loss'], after=v['after']['loss'],
                            text=(path.parent / 'report.txt').read_text(encoding='utf8')))
        return out[::-1]

    def state(self, since):
        installed = CAR.with_name('car1.yaml')
        return dict(self.ros.snapshot(), step=self.step, cond=self.cond,
                    jobs={k: dict(on=j.running(), label=j.label, code=j.code) for k, j in self.jobs.items()},
                    joystick=os.path.exists('/dev/input/js0') or os.path.exists('/dev/input/js1'),
                    discrete=self.drive_discrete if self.jobs['drive'].running() else None,
                    caps=self.ros.caps, blocked=self.ros.blocked and self.jobs['drive'].running(), runs=self.runs[-60:][::-1], coverage=self.coverage(),
                    measured=self.measured(), fits=self.fits(),
                    applied=time.strftime('%m-%d %H:%M', time.localtime(installed.stat().st_mtime))
                    if installed.exists() else None,
                    log=[x for x in list(self.lines) if x[0] > since])

    # ── 동작 ──────────────────────────────────────────────────────────
    def act(self, op, a):
        if op not in ('select', 'natnet', 'drive', 'record', 'fit', 'apply', 'measured', 'discard', 'clear'):
            raise Refuse('모르는 동작')
        with self.lock:
            return getattr(self, 'do_' + op)(a)

    def do_clear(self, a):
        with self.ros.lock:
            self.ros.trail.clear()

    def do_select(self, a):
        step = BY_ID.get(a.get('step'))
        if step is None:
            raise Refuse('모르는 단계')
        if self.jobs['record'].running() and step['id'] != self.step:
            raise Refuse('기록 중입니다. 기록을 멈춘 뒤 단계를 바꾸세요')
        conditions = step.get('conditions') or []
        cond = int(a.get('cond', 0))
        if conditions and not 0 <= cond < len(conditions):
            raise Refuse('모르는 조건')
        new = conditions[cond] if conditions else None
        old = self.ros.caps
        if new and old and new[1] > old[1] and self.ros.moving():
            raise Refuse('달리는 중에는 상한을 올릴 수 없습니다. 트리거를 놓고 바꾸세요')
        self.step, self.cond = step['id'], cond
        # 조건 없는 단계에서는 가장 느린 상한을 유지해 6 m/s 설정으로 돌아가지 않게 한다
        self.ros.caps = new or (None, 1.2)

    def do_natnet(self, a):
        job = self.jobs['natnet']
        if not a.get('on'):
            if self.jobs['record'].running():
                raise Refuse('기록 중입니다')
            return job.stop()
        if self.ros.rate['pose'].hz():
            raise Refuse('이미 다른 곳에서 모캡 pose를 받고 있습니다')
        job.start([sys.executable, '-m', 'jetson', 'natnet'], self.site.get('motive_ip') or '')

    def do_drive(self, a):
        job, step = self.jobs['drive'], BY_ID[self.step]
        if not a.get('on'):
            # VESC는 마지막 속도 명령을 유지할 수 있다. 정지 확인 전에는 명령 노드를 내리지 않는다
            if self.ros.moving():
                raise Refuse('바퀴가 돌고 있습니다. 트리거를 놓아 세운 뒤 종료하세요')
            job.stop()
            return
        if not step.get('drive'):
            raise Refuse('이 단계는 구동이 필요 없습니다')
        if job.running():
            raise Refuse('구동이 이미 실행 중입니다')
        if self.ros.rate['vesc'].hz() or self.ros.rate['cmd'].hz():
            raise Refuse('다른 터미널에서 차량 구동 프로그램이 이미 돌고 있습니다. 그쪽을 먼저 끄세요')
        if not RACE.exists():
            raise Refuse(f'{RACE} 가 없습니다')
        if not (os.path.exists('/dev/input/js0') or os.path.exists('/dev/input/js1')):
            raise Refuse('조이스틱이 연결되지 않았습니다')
        if not self.ros.caps:
            self.ros.caps = step['conditions'][self.cond]
        self.drive_discrete = bool(step.get('discrete'))
        self.ros.blocked = False
        job.start([str(RACE), 'joy'], '조향 고정' if self.drive_discrete else '조향 비례', cwd=RACE.parent,
                  env={'RACE_SLIP_MAX_SPEED': str(HARD_SPEED),
                       'RACE_SLIP_STEER_DISCRETE': '1' if self.drive_discrete else '0'})

    def do_record(self, a):
        job, step = self.jobs['record'], BY_ID[self.step]
        if not a.get('on'):
            return job.stop()
        if step['id'] not in TAGS:
            raise Refuse('이 단계는 기록이 없습니다')
        s = self.ros.snapshot()
        if not s['valid']:
            raise Refuse('모캡 추적이 정상이 아닙니다')
        if step.get('drive'):
            if not s['vesc'] or not s['cmd']:
                raise Refuse('VESC 또는 명령이 수신되지 않습니다. 구동을 먼저 시작하세요')
            if self.ros.blocked:
                raise Refuse('엑셀이 반대로 잡혔습니다. 구동을 껐다가 트리거를 놓은 채 다시 켜세요')
            if s['vesc']['fault']:
                raise Refuse(f"VESC 오류: {s['vesc']['fault_text']}")
            if self.jobs['drive'].running() and self.drive_discrete != bool(step.get('discrete')):
                raise Refuse('조향 방식이 이 단계와 다릅니다. 구동을 껐다가 다시 시작하세요')
        self.do_clear(a)
        job.start([sys.executable, '-m', 'jetson', 'record', '--tag', step['id']], step['title'])

    def do_discard(self, a):
        """Rename, never delete: recordings() only reads drive_*."""
        name = str(a.get('file'))
        path = next((p for p in sysid.recordings(self.site) if p.name == name), None)
        if path is None or (self.jobs['record'].running() and path == sysid.recordings(self.site)[-1]):
            raise Refuse('제외할 수 없는 기록입니다')
        for p in (path.with_suffix('.json'), path):
            p.rename(p.with_name('excluded_' + p.name))
        self.log(f'기록 제외: {name} → excluded_{name}')

    def do_measured(self, a):
        values = {}
        for key, (lo, hi) in MEASURED.items():
            text = str(a.get(key, '')).strip()
            if not text:
                continue
            try:
                v = float(text)
            except ValueError:
                raise Refuse(f'{key}: 숫자가 아닙니다')
            if not lo <= v <= hi:
                raise Refuse(f'{key}: {lo}~{hi} 범위를 벗어났습니다')
            values[key] = v
        if all(k in values for k in ('total_g', 'front_g', 'rear_g')):
            gap = values['front_g'] + values['rear_g'] - values['total_g']
            if abs(gap) > .02*values['total_g']:
                raise Refuse(f'앞+뒤가 전체와 {gap:+.0f} g 다릅니다 (2% 초과). 다시 재세요')
        path = sysid.measured_file(self.site)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(values, indent=2), encoding='utf8')
        self.log(f'실측값 저장: {values}')

    def do_fit(self, a):
        if self.jobs['drive'].running() or self.jobs['record'].running():
            raise Refuse('구동과 기록을 끈 뒤 실행하세요')
        self.jobs['fit'].start([sys.executable, '-m', 'jetson', 'fit'], '전체 기록')

    def do_apply(self, a):
        folder = Path(self.site['output_dir']).expanduser() / Path(str(a.get('name'))).name
        try:
            sysid.apply_command(self.site, folder)
        except (ValueError, OSError, KeyError) as error:
            raise Refuse(str(error))
        self.log(f'시뮬레이터 car1에 적용: {folder.name}')

    def close(self):
        self.jobs['record'].stop()
        self.jobs['fit'].stop()
        # 바퀴가 도는 동안에는 상한 발행과 구동을 유지한 채 기다린다
        told = False
        while self.jobs['drive'].running() and self.ros.moving():
            if not told:
                try:
                    print('바퀴가 돌고 있습니다. 트리거를 놓아 세우면 종료합니다.', flush=True)
                except OSError:            # 터미널이 이미 닫힘
                    pass
                told = True
            time.sleep(.1)
        self.jobs['drive'].stop()
        self.jobs['natnet'].stop()
        self.ros.close()


def handler(panel, port):
    hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):
            pass

        def reply(self, code, body, kind='application/json'):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', kind + '; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.headers.get('Host') not in hosts:
                return self.reply(403, dict(error='host'))
            path, _, query = self.path.partition('?')
            if path == '/':
                return self.reply(200, (HERE / 'panel.html').read_bytes(), 'text/html')
            if path == '/api/steps':
                return self.reply(200, dict(steps=STEPS, hard=HARD_SPEED, vehicle=panel.vehicle,
                                            topic=panel.site['topics']['pose']))
            if path == '/api/state':
                since = query.partition('since=')[2]
                return self.reply(200, panel.state(int(since) if since.isdigit() else 0))
            self.reply(404, dict(error='없는 경로'))

        def do_POST(self):
            # 다른 웹페이지가 노트북 브라우저를 통해 버튼을 누르지 못하게 한다
            size = int(self.headers.get('Content-Length') or 0)
            if (self.headers.get('Host') not in hosts or self.headers.get('X-Panel') != '1'
                    or self.path != '/api/do' or size > 10000):
                self.close_connection = True
                return self.reply(403, dict(error='거부'))
            try:
                body = json.loads(self.rfile.read(size))
                panel.act(body.pop('op', ''), body)
                self.reply(200, dict(ok=True))
            except Refuse as reason:
                panel.log(f'거부: {reason}')
                self.reply(409, dict(error=str(reason)))
            except (ValueError, TypeError, AttributeError, OSError) as error:
                self.reply(400, dict(error=str(error)))

    return Handler


def serve(site, vehicle, port=8770):
    panel = Panel(site, vehicle)
    server = ThreadingHTTPServer(('127.0.0.1', port), handler(panel, port))
    server.daemon_threads = True
    print(f'제어판 http://localhost:{port}  (SSH 터널로 접속, Ctrl+C로 종료)', flush=True)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):   # tmux 창을 닫아도 같은 순서로 정리
        signal.signal(sig, signal.default_int_handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        panel.close()
        server.server_close()
    return 0
