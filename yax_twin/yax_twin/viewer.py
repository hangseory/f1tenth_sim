"""MPC 주행 기록용 브라우저 뷰어. 저장한 HTML은 서버 없이도 열린다."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
import threading
import webbrowser

import numpy as np


_FIELDS = ('ep', 'step', 't', 'pose', 'pose_next', 'x', 'u', 'u_exec', 'lidar',
           'mpc_pose', 'valid', 'ok', 'solver_status', 'end_reason', 'solve_ms',
           'slip_angle', 'ay')
_STRIDE = 4  # 화면에만 적용. NPZ에는 모든 스캔을 보관한다.


def _numbers(values, places=5):
    values = np.asarray(values, dtype=float)
    return np.where(np.isfinite(values), values.round(places), None).tolist()


def map_scene(data, filename):
    x, y, h = (data['track_' + k] for k in ('x', 'y', 'heading'))

    def edges(left, right):
        return [_numbers(np.column_stack((x - np.sin(h) * n, y + np.cos(h) * n)))
                for n in (left, -right)]

    walls = edges(data['track_w_left'], data['track_w_right'])
    # 기존 v2 로그는 벽만 포함한다. MPC가 고른 통로와 실제 장애물은 따로 그린다.
    corridor = []
    if 'track_plan_left' in data:
        corridor = edges(data['track_plan_left'], data['track_plan_right'])
        if corridor == walls:
            corridor = []
    obstacles = []
    if 'obstacle_offsets' in data:
        xy, cuts = data['obstacle_xy'], data['obstacle_offsets']
        obstacles = [_numbers(xy[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]
    bumps = []
    if 'track_bumps' in data:
        for side, depths in enumerate(data['track_bumps'].T):
            # 양 끝 중 하나가 돌출된 선분. 마지막 점에서 첫 점으로 잇는 선분도 포함.
            mask = depths > 1e-5
            bumps.extend([side, int(i)] for i in np.flatnonzero(mask | np.roll(mask, -1)))
    return dict(file=Path(filename).name, track=Path(str(data.get('track', filename))).stem,
                seed=int(data.get('map_seed', -1)), mapId=str(data.get('map_id', '')),
                obstacles=obstacles, bumps=bumps, corridor=corridor,
                length=float(data['track_length']),
                center=_numbers(np.column_stack((x, y))), walls=walls)


def _scene(data, filename):
    car = json.loads(str(data['car_json']))
    return dict(**map_scene(data, filename),
                car=str(data['car_name']), body=car['geometry'], wheels=car['wheels'],
                dt=float(data['dt']), n=int(data['N']),
                angles=_numbers(data['lidar_angles'][::_STRIDE]),
                mount=_numbers([data['lidar_mount_x'], data['lidar_mount_y']]))


def _frame(row):
    # 표시에 필요한 수치만 반올림한다. 학습용 NPZ의 정밀도는 유지한다.
    frame = {key: _numbers(row[key]) for key in
             ('t', 'pose', 'pose_next', 'x', 'u', 'u_exec', 'solve_ms', 'slip_angle', 'ay')}
    frame.update(ep=int(row['ep']), step=int(row['step']), valid=bool(row['valid']),
                 ok=bool(row['ok']), status=str(row['solver_status']), end=str(row['end_reason']),
                 beams=_numbers(row['lidar'][::_STRIDE], 3),
                 plan=_numbers(row['mpc_pose'][:, :2]) if row['ok'] else [])
    return _json(frame)


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')


def _template(scene, live):
    template = Path(__file__).with_name('viewer.html').read_text(encoding='utf8')
    before, after = template.split('/*FRAMES*/')
    return before.replace('/*SCENE*/', _json(dict(scene, live=live))), after


def save_replay(data, source, output):
    """Use only recorded data. The original track and model files are unnecessary."""
    if int(data.get('schema_version', 0)) != 2:
        raise ValueError('재생에는 MPC 예측을 포함한 v2 로그가 필요합니다. collect_teacher.py로 다시 수집하세요.')
    output = Path(output)
    if output.resolve() == Path(source).resolve() or output.suffix.lower() != '.html':
        raise ValueError('로그와 다른 .html 파일을 지정하세요.')
    # NpzFile decodes the entire array on each access. Extract each field once.
    fields = {k: data[k] for k in _FIELDS}
    size = len(fields['ep'])
    if not size or any(len(arr) != size for arr in fields.values()):
        raise ValueError('로그의 행 개수가 올바르지 않습니다.')
    before, after = _template(_scene(data, source), False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf8') as f:
        f.write(before)
        for i in range(size):
            if i:
                f.write(',\n')
            f.write(_frame({k: v[i] for k, v in fields.items()}))
        f.write(after)
    print(f'리플레이 저장 {output.resolve()}', flush=True)


class Viewer:
    """Stream new frames over loopback. The solver never waits for the browser."""

    def __init__(self, source, output, live, *, args, open_browser=True):
        self.source, self.output, self.live = source, output, live
        self.args, self.open_browser = args, open_browser
        self.server = None
        self.frames = []
        self.closed = False
        self.changed = threading.Condition()
        self.root = '/' + secrets.token_urlsafe(18) + '/'

    def __enter__(self):
        return self

    def _start(self, scene):
        page = ''.join(_template(scene, True)).encode()
        viewer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path not in (viewer.root, viewer.root + 'events'):
                    self.send_error(404)
                    return
                stream = self.path.endswith('events')
                self.send_response(200)
                self.send_header('Content-Type', ('text/event-stream' if stream else 'text/html') + '; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                if not stream:
                    self.wfile.write(page)
                    return
                i = 0
                try:
                    while True:
                        with viewer.changed:
                            viewer.changed.wait_for(lambda: i < len(viewer.frames) or viewer.closed)
                            if i == len(viewer.frames):
                                self.wfile.write(b'event: finished\ndata: {}\n\n')
                                return
                            frame = viewer.frames[i]
                        self.wfile.write(b'data: ' + frame + b'\n\n')
                        i += 1
                except ConnectionError:
                    pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_port}{self.root}'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        print(f'실시간 화면 {self.url}', flush=True)
        if self.open_browser:
            webbrowser.open(self.url)

    def update(self, env, row):
        if self.live:
            if self.server is None:
                from .teacher import metadata
                self._start(_scene(metadata(env, self.args), self.source))
            frame = _frame(row).encode()
            with self.changed:
                self.frames.append(frame)
                self.changed.notify_all()

    def finish(self, data):
        save_replay(data, self.source, self.output)

    def __exit__(self, exc_type, exc, tb):
        if self.server:
            with self.changed:
                self.closed = True
                self.changed.notify_all()
            self.server.shutdown()
            self.server.server_close()
