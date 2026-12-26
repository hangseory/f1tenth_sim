"""시드로 재현하는 폐곡선 트랙, 불규칙한 좌우 벽과 정적 장애물."""

import json

import numpy as np

from .track import Track

# 스플라인 기준점. 같은 계열도 종횡비, 굴곡, 회전 방향, 벽과 장애물 배치가 달라진다.
_SHAPES = {
    'oval': [(-3, 0), (-2, -1.7), (0, -2), (2, -1.7), (3, 0), (2, 1.7), (0, 2), (-2, 1.7)],
    'kidney': [
        (-3.6, 0),
        (-2.4, -1.6),
        (0, -1.9),
        (2.4, -1.6),
        (3.6, 0),
        (2.4, 1.8),
        (0, 1.05),
        (-2.4, 1.8),
    ],
    'chicane': [
        (-4, -0.5),
        (-3, -2.1),
        (-1.5, -2.2),
        (1.5, -1.15),
        (3, -1.2),
        (4, 0.4),
        (3, 2.1),
        (1.5, 2.2),
        (-1.5, 1.05),
        (-3, 1.2),
    ],
    'triangle': [
        (-3.3, -0.6),
        (-2.5, -1.9),
        (0, -2),
        (2.5, -1.9),
        (3.3, -0.6),
        (2.2, 1),
        (0, 2.5),
        (-2.2, 1),
    ],
    'lobe': [
        (-3, -1.3),
        (-2, -2.6),
        (0, -2.8),
        (2, -2.6),
        (3, -1.3),
        (2.3, 0.1),
        (0.6, 0.65),
        (0, 2.2),
        (-1.5, 3),
        (-3, 2),
        (-3.1, 0.4),
    ],
}
SHAPES = ('random', 'oval', 'kidney', 'chicane', 'stadium', 'triangle', 'lobe')
_TRACK_KEYS = ('s', 'x', 'y', 'heading', 'kappa', 'w_left', 'w_right')


def map_arguments(parser):
    group = parser.add_argument_group('랜덤 맵 생성')
    group.add_argument('--shape', choices=SHAPES, default='random', help='기준선 계열')
    group.add_argument('--obstacles', type=int, help='독립 정적 장애물 수 (기본 1~3)')
    group.add_argument('--protrusions', type=int, help='벽 돌출부 수 (기본 3~5)')
    group.add_argument('--roughness', type=float, default=1.0, help='벽 불규칙도 0~2')


def from_args(args, seed):
    return generate_track(
        seed,
        shape=args.shape,
        obstacles=args.obstacles,
        protrusions=args.protrusions,
        roughness=args.roughness,
    )


def _stadium(rng, clockwise):
    """긴 직선 두 개와 양 끝의 곡률 전이 구간. 반 바퀴씩 대칭으로 적분해 닫는다."""
    straight, radius = rng.uniform(4.0, 10.0), rng.uniform(1.4, 2.1)
    length = straight + np.pi * radius
    count = int(np.ceil(length / 0.075))
    ds = length / count
    s = np.arange(count) * ds
    dist = np.minimum(s - straight / 2, length - straight / 2 - s)
    k = np.clip(dist / 0.48, 0, 1)
    k *= (-1 if clockwise else 1) * np.pi / (ds * k.sum())
    k = np.tile(k, 2)
    heading = np.cumsum(k) * ds - k * ds / 2
    tangent = heading + k * ds / 2
    x = np.r_[0, np.cumsum(ds * np.cos(tangent[:-1]))]
    y = np.r_[0, np.cumsum(ds * np.sin(tangent[:-1]))]
    return np.arange(2 * count) * ds, x, y, heading, k


def _center(rng, shape, clockwise):
    """주기 스플라인을 호 길이로 재표본화하고 좁은 회전과 비인접 구간의 겹침을 거른다."""
    if shape == 'stadium':
        return _stadium(rng, clockwise)

    from scipy.interpolate import CubicSpline
    from scipy.spatial import cKDTree

    points = np.asarray(_SHAPES[shape], float) * rng.uniform(0.88, 1.16, 2)
    points += rng.uniform(-0.2, 0.2, points.shape)
    if clockwise:
        points = points[::-1]
    knots = np.vstack((points, points[0]))
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=1))]
    curve = CubicSpline(u, knots, bc_type='periodic')
    dense = np.linspace(0, u[-1], 2049)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve(dense), axis=0), axis=1))]
    scale = max(rng.uniform(1.05, 1.34), abs(_curvature(curve, dense)).max() / 0.86)
    length = arc[-1] * scale
    if length > 41:
        return
    count = int(np.ceil(length / 0.075))
    grid = np.interp(np.arange(count) * arc[-1] / count, arc, dense)
    p = curve(grid) * scale
    # ±0.87 m 이내 벽을 놓을 수 있도록 비인접 구간을 확인한다.
    pairs = cKDTree(p).query_pairs(1.85, output_type='ndarray')
    gap = np.diff(pairs, axis=1).ravel()
    if np.any(np.minimum(gap, count - gap) * length / count > 2.35):
        return
    k = _curvature(curve, grid) / scale
    # 시작점을 곧은 구간 근처에 두고 샘플 0에서부터 누적 거리를 다시 계산한다.
    first = rng.choice(np.flatnonzero(abs(k) <= np.quantile(abs(k), 0.28)))
    x, y = np.roll(p, -first, axis=0).T
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    heading = np.arctan2(*curve(grid, 1).T[::-1])
    return s, x, y, np.roll(heading, -first), np.roll(k, -first)


def _curvature(curve, u):
    dx, dy = curve(u, 1).T
    ddx, ddy = curve(u, 2).T
    return (dx * ddy - dy * ddx) / (dx * dx + dy * dy) ** 1.5


def _walls(rng, s, length, roughness):
    # 서로 다른 주기의 선형 보간으로 긴 사선과 짧은 꺾임을 섞는다.
    widths = np.empty((len(s), 2))
    for side in range(2):
        w = rng.uniform(0.59, 0.74)
        for spacing, amp in ((3.2, 0.16), (0.84, 0.11), (0.30, 0.044)):
            knots = np.linspace(0, length, round(length / spacing), endpoint=False)
            w += roughness * np.interp(s, knots, rng.uniform(-amp, amp, len(knots)), period=length)
        widths[:, side] = np.clip(w, 0.43, 0.87)
    return widths


def _polygon(rng, track, s, n):
    """장애물 꼭짓점은 실제 지도 좌표다. 모두 볼록한 정적 물체다."""
    shape = str(rng.choice(['box', 'barrel', 'parked_car', 'barrier']))
    if shape == 'barrel':
        t = np.arange(12) * np.pi / 6
        local = np.column_stack([np.cos(t), np.sin(t)]) * rng.uniform(0.09, 0.155)
    else:
        size = {
            'box': rng.uniform(0.18, 0.32, 2),
            'parked_car': (0.485, 0.28),
            'barrier': (0.48, 0.125),
        }[shape]
        local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size / 2
    angle = float(track.heading_at(s) + rng.uniform(-0.23, 0.23))
    c, sn = np.cos(angle), np.sin(angle)
    polygon = local @ np.array([[c, sn], [-sn, c]]) + track.xy(s, n)
    return shape, polygon


def _place_obstacle(rng, tr, i):
    """하나의 고정 우회 방향을 선택해 MPC의 비볼록 좌우 선택 문제를 피한다."""
    s = tr.s[i]
    side = rng.choice([-1, 1])  # +1이면 왼쪽에 두고 오른쪽으로 우회
    n = side * rng.uniform(0.015, 0.30)
    shape, polygon = _polygon(rng, tr, s, n)
    # 각 꼭짓점의 Frenet 횡좌표를 구해 물체를 감싸는 구간을 얻는다.
    coords = []
    for x, y in polygon:
        tr.reset()
        coords.append(tr.frenet(x, y, 0)[:2])
    coords = np.asarray(coords)
    tr.reset()
    lo, hi = coords[:, 1].min() - 0.035, coords[:, 1].max() + 0.035
    radius = max(abs(coords[:, 0] - s)) + 0.075
    dist = abs(tr.s - s)
    near = dist <= radius
    if min(tr.w_left[near].min() - hi, tr.w_right[near].min() + lo) < 0.055:
        return False
    # 장애물 앞뒤 차체 길이 여유와 완만한 진입·복귀를 둔다.
    boundary, edge = (tr.plan_left, lo) if side > 0 else (tr.plan_right, -hi)
    ramp = np.maximum(dist - radius - 0.31, 0)
    np.minimum(boundary, edge + 0.72 * ramp, out=boundary)
    tr.obstacles.append(polygon)
    tr.map_info['objects'].append(
        dict(kind=shape, s=float(s), n=float(n), pass_side='right' if side > 0 else 'left')
    )
    return True


def _layout(rng, center, info, obstacles, protrusions, roughness):
    from scipy.ndimage import minimum_filter1d

    s, x, y, h, k = center
    length = s[-1] + np.hypot(x[0] - x[-1], y[0] - y[-1])
    widths = _walls(rng, s, length, roughness)
    bumps = np.zeros_like(widths)
    # 앞뒤 1.6 m는 출발/결승용으로 남기며, 각 이벤트가 겹치지 않게 나눈다.
    count = obstacles + protrusions
    if count > 0 and (length - 3.2) / count < 1.85:
        return
    span = (length - 3.2) / max(1, count)
    centers = 1.6 + span * (np.arange(count) + rng.uniform(0.37, 0.63, count))
    indices = np.searchsorted(s, centers)
    # 독립 장애물은 상대적으로 직선인 구간에 우선 배치한다.
    indices = indices[np.argsort(abs(k[indices]) + rng.uniform(0, 0.38, count))]
    info = dict(info, objects=[], protrusions=[])
    for i in indices[obstacles:]:
        side = int(rng.integers(2))
        depth = rng.uniform(0.13, 0.43)
        half = rng.uniform(0.05, 0.40)
        rise, fall = rng.uniform(0.14, 0.67, 2)
        d = s - s[i]
        profile = np.clip(np.minimum(1 + (d + half) / rise, 1 + (half - d) / fall), 0, 1)
        if rng.random() < 0.4:
            profile = 0.5 - 0.5 * np.cos(np.pi * profile)
        drop = np.minimum(depth * profile, widths[:, side] - 0.19)
        bumps[:, side] += drop
        widths[:, side] -= drop
        info['protrusions'].append(
            dict(s=float(s[i]), side=['left', 'right'][side], depth=float(drop.max()))
        )
    tr = Track.from_arrays(*center, *widths.T)
    tr.map_info, tr.bumps = info, bumps
    # 차체 모서리가 좁은 돌출부에 걸리지 않도록 주변 폭의 최솟값을 사용한다.
    tr.plan_left, tr.plan_right = minimum_filter1d(widths, size=9, axis=0, mode='wrap').T.copy() - 0.045
    for i in indices[:obstacles]:
        if not _place_obstacle(rng, tr, i):
            return
    if (tr.plan_left + tr.plan_right).min() < 0.48:
        return
    # 고정 출발과 무작위 출발 모두 앞쪽으로 최소 1 m 가량 여유가 있는 중앙에서 시작한다.
    clear = minimum_filter1d(np.minimum(tr.plan_left, tr.plan_right), size=21, origin=-5, mode='wrap')
    tr.start_s = s[clear >= 0.24]
    if not len(tr.start_s) or tr.start_s[0] != 0:
        return
    return tr


def generate_track(seed, *, shape='random', obstacles=None, protrusions=None, roughness=1.0):
    """같은 시드와 옵션에서 같은 트랙을 생성한다. 통과할 수 없는 배치는 다시 뽑는다."""
    if shape not in SHAPES or not 0 <= roughness <= 2 or seed < 0:
        raise ValueError('맵 계열, 시드(0 이상), 벽 불규칙도(0~2)를 확인하세요.')
    if any(n is not None and not 0 <= n <= 12 for n in (obstacles, protrusions)):
        raise ValueError('장애물과 돌출부 수는 각각 0~12개 범위입니다.')
    rng = np.random.default_rng(seed)
    family = str(rng.choice(SHAPES[1:])) if shape == 'random' else shape
    cw = bool(rng.integers(2))
    info = dict(
        version=1,
        seed=int(seed),
        shape=family,
        clockwise=cw,
        roughness=float(roughness),
        requested_shape=shape,
        requested_obstacles=obstacles,
        requested_protrusions=protrusions,
    )
    for _ in range(60):
        center = _center(rng, family, cw)
        if center is None:
            continue
        for _ in range(8):
            no = int(rng.integers(1, 4)) if obstacles is None else obstacles
            nb = int(rng.integers(3, 6)) if protrusions is None else protrusions
            tr = _layout(rng, center, info, no, nb, roughness)
            if tr is not None:
                return tr
    raise ValueError(f'시드 {seed} 배치 생성 실패. 장애물 수나 돌출부 수를 줄여 주세요.')


def map_fields(tr):
    """맵 NPZ와 교사 로그에서 동일한 숫자 배열로 형상을 보존한다."""
    from hashlib import sha256

    data = {'track_' + k: getattr(tr, k) for k in _TRACK_KEYS}
    vertices = np.vstack(tr.obstacles) if tr.obstacles else np.empty((0, 2))
    data.update(
        track_length=tr.length,
        track_bumps=tr.bumps,
        track_plan_left=tr.plan_left,
        track_plan_right=tr.plan_right,
        track_start_s=tr.start_s,
        obstacle_xy=vertices,
        obstacle_offsets=np.cumsum([0] + [len(p) for p in tr.obstacles]),
        map_seed=tr.map_info['seed'] if tr.map_info else -1,
        map_info_json=json.dumps(tr.map_info, sort_keys=True),
    )
    # 물리적으로 같은 트랙은 다른 실행/시드에서도 같은 ID로 데이터 분할에 쓴다.
    geom = sha256()
    for key in (
        'track_x',
        'track_y',
        'track_heading',
        'track_w_left',
        'track_w_right',
        'obstacle_xy',
        'obstacle_offsets',
    ):
        geom.update(np.asarray(data[key], dtype='<f8').tobytes())
    data['map_id'] = geom.hexdigest()[:20]
    return data


def load_map(path):
    """맵 파일 또는 맵이 포함된 주행 로그에서 track을 복원한다."""
    with np.load(path, allow_pickle=False) as z:
        if 'map_info_json' not in z:
            raise ValueError('랜덤 맵 생성기에서 저장한 맵 또는 맵 형상이 포함된 로그가 필요합니다.')
        track = Track.from_arrays(*(z['track_' + k] for k in _TRACK_KEYS))
        track.map_info = json.loads(str(z['map_info_json']))
        track.bumps = z['track_bumps']
        track.plan_left, track.plan_right = z['track_plan_left'], z['track_plan_right']
        track.start_s = z['track_start_s']
        xy, offsets = z['obstacle_xy'], z['obstacle_offsets']
        track.obstacles = [xy[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
    return track
