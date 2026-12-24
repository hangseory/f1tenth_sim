"""Offline identification of car 1 from recorded joystick runs. Does not import ROS.

Order matters: marker/speed scale -> steering map -> wheel response -> servo response -> tyres.
Poses are always recomputed from the raw marker columns, so runs recorded before calibration stay usable.
"""
import copy
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from .session import CAR, HERE, segments

sys.path.insert(0, str(HERE.parent / 'yax_twin'))
from yax_twin import dynamics as D  # noqa: E402
from yax_twin.params import PARAM_NAMES, Car  # noqa: E402

DT = 0.01
SG = 15                    # 0.15 s. mocap 정지 흔들림 0.1 mm라 MLCS의 31점보다 짧게 써도 된다
HORIZON = 1.0              # 예측 창. MLCS 동정과 같은 1초
V_MIN = 0.6                # 이 아래는 시뮬레이터가 운동학 모델과 섞는 구간
SCALE = np.array([0.10, 0.05, 0.20])       # vx, vy, r 잔차 1단위
FREE = ['I_z', 'Cd0', 'Cd1', 'Cd2',
        'By_f', 'Cy_f', 'Dy_f', 'Ey_f', 'Bx_f', 'Dx_f',
        'By_r', 'Cy_r', 'Dy_r', 'Ey_r', 'Bx_r', 'Dx_r']
RAW = ['time', 'marker_x', 'marker_y', 'marker_yaw', 'cmd_speed', 'cmd_steer', 'motor_rpm',
       'recv', 'cmd_recv', 'vesc_recv']


# ── 입력 ────────────────────────────────────────────────────────────────
def measured_file(site):
    return Path(site['output_dir']).expanduser() / 'measured.json'


def base_car(site):
    """car.yaml with scale/ruler measurements of car 1 applied. Returns (raw, notes)."""
    raw = yaml.safe_load(CAR.read_text(encoding='utf8'))
    path = measured_file(site)
    m = json.loads(path.read_text(encoding='utf8')) if path.exists() else {}
    notes = []
    g = raw['geometry']
    if m.get('wheelbase_m'):
        ratio = g['lr'] / g['wheelbase']
        g['wheelbase'] = m['wheelbase_m']
        g['lr'] = ratio * g['wheelbase']
    if m.get('total_g'):
        raw['mass'] = m['total_g'] / 1000
    else:
        notes.append('질량 재측정 안 함. car.yaml 값 사용')
    if m.get('front_g') and m.get('rear_g'):
        g['lr'] = g['wheelbase'] * m['front_g'] / (m['front_g'] + m['rear_g'])
    else:
        notes.append('앞뒤 하중 재측정 안 함. car.yaml 값 사용')
    g['lr'] = round(g['lr'], 5)
    g['lf'] = round(g['wheelbase'] - g['lr'], 5)
    if m.get('friction'):
        raw['friction'] = m['friction']
    else:
        notes.append('횡마찰 미측정. 0.41(다른 차) 고정. 타이어 D와 곱으로만 의미가 있음')
    raw['vehicle_params'][1] = g['lr']
    raw['vehicle_params'][0] = m.get('I_z') or round(raw['mass'] * g['lf'] * g['lr'], 5)
    raw['ocp']['wall_heading_r'] = round(g['lr'] + g['rear_overhang'], 5)
    return raw, notes, bool(m.get('I_z'))


class Run:
    """One recording resampled to 10 ms, in the marker frame until calibrate() is applied."""

    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads(self.path.with_suffix('.json').read_text(encoding='utf8'))
        self.tag = self.meta.get('tag') or ''
        self.parts = []
        self.pushed = self.tag == 'push'       # 전원 없이 손으로 민 기록. 명령과 ERPM이 없다
        with self.path.open(encoding='utf8', newline='') as f:
            for a in segments(csv.DictReader(f), RAW[:4] if self.pushed else RAW):
                if self.pushed:
                    a = np.vstack([a, np.zeros((3, a.shape[1])), np.tile(a[0], (3, 1))])
                part = self._resample(a)
                if part:
                    self.parts.append(part)

    @staticmethod
    def _resample(a):
        from scipy.signal import savgol_filter
        t, x, y, yaw, cv, cd, rpm, recv, crecv, vrecv = a
        grid = np.arange(t[0], t[-1], DT)
        if len(grid) < 2 * SG:
            return None

        def sg(v, deriv):
            return savgol_filter(np.interp(grid, t, v), SG, 2, deriv=deriv, delta=DT)

        def change_times(when):
            when = np.maximum.accumulate(when)
            return np.unique(when, return_index=True)

        tc, ic = change_times(t + crecv - recv)
        tv, iv = change_times(t + vrecv - recv)
        hold = np.clip(np.searchsorted(tc, grid, side='right') - 1, 0, None)
        yaw = np.unwrap(yaw)
        psi, c = sg(yaw, 0), SG // 2
        dx, dy = sg(x, 1), sg(y, 1)
        out = dict(t=grid, x=sg(x, 0), y=sg(y, 0), yaw=psi, r=sg(yaw, 1),
                   mx=dx*np.cos(psi) + dy*np.sin(psi), my=-dx*np.sin(psi) + dy*np.cos(psi),
                   u=cv[ic][hold], steer=cd[ic][hold], rpm=np.interp(grid, tv, rpm[iv]))
        return {k: v[c:-c] for k, v in out.items()}


def load_runs(paths):
    runs = []
    for path in paths:
        run = Run(path)
        if run.parts:
            runs.append(run)
        else:
            print(f'건너뜀 (유효 구간 없음): {run.path.name}')
    return runs


def recordings(site):
    """Recorder CSVs only, oldest first."""
    folder = Path(site['output_dir']).expanduser()
    return sorted(p for p in folder.glob('drive_*.csv')
                  if not p.name.endswith('.cog.csv') and p.with_suffix('.json').exists())


# ── 정상 구간 ───────────────────────────────────────────────────────────
def steady_mask(p, speed, settle=0.6):
    """Commands unchanged for `settle` seconds and speed/yaw rate no longer moving."""
    n = int(settle / DT)
    changed = np.r_[True, (np.abs(np.diff(p['u'])) > 0.05) | (np.abs(np.diff(p['steer'])) > 0.01)]
    last = np.maximum.accumulate(np.where(changed, np.arange(len(changed)), 0))
    calm = np.arange(len(changed)) - last >= n
    k = 20
    acc, ang = np.zeros(len(speed)), np.zeros(len(speed))
    if len(speed) > 2 * k:
        acc[k:-k] = (speed[2*k:] - speed[:-2*k]) / (2*k*DT)
        ang[k:-k] = (p['r'][2*k:] - p['r'][:-2*k]) / (2*k*DT)
    return calm & (np.abs(acc) < 0.4) & (np.abs(ang) < 1.0) & (speed > V_MIN)


def summarize(path):
    """Coverage for the panel: which steady (steer, speed) conditions a recording contains."""
    run = Run(path)
    out = dict(file=run.path.name, tag=run.tag, valid_s=0., vmax=0., ay95=0., conditions=[])
    speed, ay, cond = [], [], {}
    for p in run.parts:
        v = np.hypot(p['mx'], p['my'])
        speed.append(v)
        ay.append(np.abs(v * p['r']))
        ok = steady_mask(p, v)
        for s, u in {(round(a, 2), round(b, 1)) for a, b in zip(p['steer'][ok], p['u'][ok])}:
            m = ok & (np.abs(p['steer'] - s) < 0.006) & (np.abs(p['u'] - u) < 0.051)
            c = cond.setdefault((s, u), [0., [], []])
            c[0] += m.sum() * DT
            c[1].append(v[m])
            c[2].append(p['r'][m])
    if speed:
        speed, ay = np.concatenate(speed), np.concatenate(ay)
        out.update(valid_s=round(len(speed) * DT, 1), vmax=round(float(speed.max()), 2),
                   ay95=round(float(np.percentile(ay, 95)), 2))
    for (s, u), (sec, v, r) in sorted(cond.items()):
        if sec < 0.5:
            continue
        v, r = float(np.median(np.concatenate(v))), float(np.median(np.concatenate(r)))
        out['conditions'].append(dict(steer=float(s), speed=float(u), sec=round(float(sec), 1), v=round(v, 2),
                                      radius=round(v/abs(r), 2) if abs(r) > .05 else None, ay=round(v*r, 2)))
    return out


# ── 1. 마커 보정과 속도 환산 ────────────────────────────────────────────
def calibrate(runs):
    """Marker offsets from slow driving or hand pushing plus steady circles, then ERPM scale.

    Marker frame, body yaw = marker yaw + offset. Rear slip angle grows with v*r, so
        my = tan(yaw_offset)*mx - offset_x*r - C*mx*|mx|*r
    Slow runs fix offset_x, faster circles fix C; circles alone cannot separate the two well.
    Forward: rear speed = rpm/gain = marker + -offset_y*r.
    """
    def collect(chosen, mask):
        rows = [np.c_[p['mx'], p['my'], p['r'], p['rpm']][mask(p)] for run in chosen for p in run.parts]
        return np.concatenate(rows) if rows else np.empty((0, 4))

    slow = collect([r for r in runs if r.pushed], lambda p: np.abs(p['mx']) > 0.1)
    steady = collect([r for r in runs if not r.pushed],
                     lambda p: steady_mask(p, np.hypot(p['mx'], p['my'])) & (p['mx'] > 0.1))
    mx, my, r, rpm = steady.T
    left, right = (r > 0.3).sum()*DT, (r < -0.3).sum()*DT
    if min(left, right) < 5:
        raise ValueError(f'좌우 정상 원선회가 각각 5초 이상 필요합니다 (좌 {left:.1f}초, 우 {right:.1f}초)')
    pushed = min((slow[:, 2] > 0.2).sum(), (slow[:, 2] < -0.2).sum())*DT >= 3
    linear = steady[np.abs(mx*r) < 2.0]             # 이보다 크면 슬립각이 횡가속에 비례하지 않는다
    groups = [g for g in ((slow, linear) if pushed else (linear,)) if len(g)]

    def lateral_fit(groups):
        d = np.concatenate(groups)
        w = np.concatenate([np.full(len(g), len(g)**-.5) for g in groups])
        A = np.c_[d[:, 0], -d[:, 2], -d[:, 0]*np.abs(d[:, 0])*d[:, 2]]
        sol, *_ = np.linalg.lstsq(A*w[:, None], d[:, 1]*w, rcond=None)
        return sol, float(np.std(d[:, 1] - A @ sol))

    sol, lateral = lateral_fit(groups)
    yaw_offset = math.atan(sol[0])
    c, s = math.cos(yaw_offset), math.sin(yaw_offset)
    forward, B = c*mx + s*my, np.c_[rpm, r]
    speed, *_ = np.linalg.lstsq(B, forward, rcond=None)
    return dict(yaw_offset=yaw_offset, offset_x=float(sol[1]*c), offset_y=float(speed[1]),
                erpm_per_mps=float(1/speed[0]), pushed=bool(pushed), residual_lateral=lateral,
                offset_x_each=[float(lateral_fit([g])[0][1]*c) for g in groups],
                residual_speed=float(np.std(forward - B @ speed)), left_s=float(left), right_s=float(right))


def to_cog(runs, cal, lr):
    """Body velocities at the centre of gravity, plus wheel speed in real m/s."""
    c, s = math.cos(cal['yaw_offset']), math.sin(cal['yaw_offset'])
    for run in runs:
        for p in run.parts:
            bx, by = c*p['mx'] + s*p['my'], -s*p['mx'] + c*p['my']
            p['vx'] = bx - p['r']*cal['offset_y']
            p['vy'] = by + p['r']*(cal['offset_x'] + lr)
            p['ws'] = p['rpm'] / cal['erpm_per_mps']


# ── 2. 조향 맵 ──────────────────────────────────────────────────────────
def steering_map(runs, L, lr):
    """Steady turns: road angle = front axle travel direction + front slip(ay).

    The slip curve (odd cubic) is shared by every commanded angle, so each angle needs several speeds.
    """
    cmd, travel, ay = [], [], []
    for run in runs:
        for p in run.parts:
            m = steady_mask(p, p['vx'])
            cmd.append(np.round(p['steer'][m], 2))
            travel.append(np.arctan((p['vy'][m] + (L-lr)*p['r'][m]) / p['vx'][m]))
            ay.append(p['vx'][m] * p['r'][m])
    cmd, travel, ay = map(np.concatenate, (cmd, travel, ay))
    keep = np.abs(ay) < 3.0             # 한계 근처는 앞뒤 힘이 섞여 맵에서 제외
    cmd, travel, ay = cmd[keep], travel[keep], ay[keep]
    levels = [round(float(c), 2) for c in np.unique(cmd) if (cmd == c).sum()*DT >= 1.0]
    both = sorted(c for c in levels if c > .05 and -c in levels)
    if len(both) < 2:
        raise ValueError('조향 맵에는 좌우 모두 기록한 조향각이 2개 이상 필요합니다')
    m = np.isin(cmd, levels)
    # 표본이 많은 조건이 곡선을 독점하지 않도록 (조향, 속도)별로 같은 무게
    _, group, size = np.unique(np.c_[cmd[m], np.round(ay[m]*2)], axis=0, return_inverse=True, return_counts=True)
    w = 1/np.sqrt(size[group.ravel()])
    A = np.c_[np.stack([(cmd[m] == c).astype(float) for c in levels], 1), -ay[m], -ay[m]**3]
    sol, *_ = np.linalg.lstsq(A*w[:, None], travel[m]*w, rcond=None)
    at = dict(zip(levels, sol))
    bias = float(np.mean([(at[c] + at[-c]) / 2 for c in both]))
    act = np.maximum.accumulate([(at[c] - at[-c]) / 2 for c in both])
    return dict(map_cmd=[0.0] + both, map_act=[0.0] + [round(float(a), 4) for a in act], bias=bias,
                front_slip=[float(sol[-2]), float(sol[-1])])


# ── 3. 바퀴 속도 응답 ───────────────────────────────────────────────────
def wheel_response(runs):
    """1 s windows integrated from the command only, first order with limits (MLCS actuator_id).

    Windows that touch standstill are left out when enough others exist: the sensorless motor engages
    about 0.3 s late from rest, which a first-order model would absorb as a sluggish time constant.
    """
    from scipy.optimize import least_squares
    U, W = [], []
    n, lag = int(1/DT), 10
    for run in runs:
        for p in run.parts:
            for i in range(lag, len(p['u']) - n, n//2):
                u, w = p['u'][i-lag:i+n], p['ws'][i:i+n]
                if u.min() >= 0 and w.min() > -0.2 and np.ptp(u) > 0.4:
                    U.append(u)
                    W.append(w)
    if len(U) < 5:
        raise ValueError(f'속도 계단 창이 {len(U)}개뿐입니다. 급가속·정지를 10회 이상 기록하세요')
    U, W = np.array(U), np.array(W)
    moving = W.min(1) > V_MIN
    if moving.sum() >= 20:
        U, W = U[moving], W[moving]

    def simulate(q, delay):
        tau, acc, dec, scale = q
        w, out = W[:, 0].copy(), np.empty_like(W)
        for k in range(W.shape[1]):
            out[:, k] = w
            w = w + DT*np.clip((scale*U[:, lag+k-delay] - w)/tau, -dec, acc)
        return out

    best = None
    for delay in (0, 2, 4, 6, 8):
        for tau in (0.08, 0.2, 0.45):
            fit = least_squares(lambda q: (simulate(q, delay) - W)[:, ::4].ravel(), (tau, 5., 5., 1.),
                                bounds=((.02, .3, .3, .7), (1.5, 40., 40., 1.3)), loss='soft_l1', f_scale=.2)
            if best is None or fit.cost < best[0]:
                best = fit.cost, delay, fit.x
    _, delay, (tau, acc, dec, scale) = best
    rmse = float(np.sqrt(np.mean((simulate(best[2], delay) - W)**2)))
    return dict(delay=delay*DT, tau=float(tau), acc=float(acc), dec=float(dec), scale=float(scale),
                rmse=rmse, windows=len(U), moving_only=bool(moving.sum() >= 20),
                start_delay=start_delay(runs))


def start_delay(runs):
    """Median time from a throttle step at rest to 0.6 m/s wheel speed. Not part of the simulator model."""
    out = []
    for run in runs:
        for p in run.parts:
            u, w = p['u'], p['ws']
            for i in np.flatnonzero((u[1:] > 1) & (u[:-1] <= 1)):
                if i > 30 and np.abs(w[i-30:i]).max() < .15 and u[i+1:i+100].min() > 1:
                    hit = np.flatnonzero(w[i:i+200] > .6)
                    if len(hit):
                        out.append(hit[0]*DT)
    return float(np.median(out)) if len(out) >= 3 else None


# ── 4·5. 서보 응답과 타이어 ─────────────────────────────────────────────
def road_angle(p, steer, delay, rate):
    """Commanded steering -> modelled road wheel angle (map, bias, pure delay, slew limit)."""
    target = np.sign(p['steer'])*np.interp(np.abs(p['steer']), steer['map_cmd'], steer['map_act'])
    k = int(round(delay/DT))
    target = np.r_[np.full(k, target[0]), target[:len(target)-k]] + steer['bias']
    out, step, now = np.empty_like(target), rate*DT, target[0]
    for i, v in enumerate(target):
        now += min(max(v - now, -step), step)
        out[i] = now
    return out


def windows(runs, stride=0.25):
    """1 s prediction windows of forward driving without impacts: list of (part, start)."""
    n, out = int(HORIZON/DT), []
    for run in runs:
        for p in run.parts:
            ax = np.gradient(p['vx'], DT) - p['vy']*p['r']
            ay = np.gradient(p['vy'], DT) + p['vx']*p['r']
            bad = (p['vx'] < V_MIN) | (p['ws'] < 0.1) | (np.hypot(ax, ay) > 9.0)
            total = np.r_[0, np.cumsum(bad)]
            out += [(p, i) for i in range(0, len(bad)-n-1, int(stride/DT)) if total[i+n+1] == total[i]]
    return out


def choose(wins, limit, seed=0):
    """Even out lateral acceleration so slow circles do not drown the grip limit."""
    if len(wins) <= limit:
        return wins
    n = int(HORIZON/DT)
    ay = np.array([np.abs(p['vx'][i:i+n]*p['r'][i:i+n]).max() for p, i in wins])
    bins = np.digitize(ay, [1, 2, 3, 4])
    weight = 1/np.bincount(bins, minlength=5)[bins]
    pick = np.random.default_rng(seed).choice(len(wins), limit, replace=False, p=weight/weight.sum())
    return [wins[i] for i in pick]


def stack(wins, angles):
    n = int(HORIZON/DT) + 1

    def take(get):
        return np.array([get(p)[i:i+n] for p, i in wins])
    return dict(ws=take(lambda p: p['ws']), delta=take(lambda p: angles[id(p)]),
                y=np.stack([take(lambda p, k=k: p[k]) for k in ('vx', 'vy', 'r')], -1))


def rollout(params, data, raw, angle_scale=1.0):
    """Predict (vx, vy, r) for 1 s. params: (30,) or (K, 30) evaluated together -> (K, W, T, 3)."""
    angle_scale = np.reshape(angle_scale, (-1, 1))
    params = np.atleast_2d(params)
    p = [params[:, i][:, None] for i in range(params.shape[1])]
    K, (M, T) = len(params), data['ws'].shape
    x = [np.broadcast_to(data['y'][:, 0, j], (K, M)).copy() for j in range(3)]
    out = np.empty((K, M, T, 3))
    L, mass, fix, h = raw['geometry']['wheelbase'], raw['mass'], raw['rear_slip_fix'], DT/2

    def f(s, ws, de):
        vx = np.maximum(s[0], 0.2)
        return D.body_dynamics(vx, s[1], s[2], raw['friction'], ws, de, p, mass, L, raw['g'], fix, D.NP)

    with np.errstate(all='ignore'):
        for k in range(T):
            for j in range(3):
                out[:, :, k, j] = x[j]
            if k == T-1:
                break
            for sub in range(2):
                a = [(1-w)*data['ws'][:, k] + w*data['ws'][:, k+1] for w in (sub/2, sub/2+.25, sub/2+.5)]
                b = [angle_scale*((1-w)*data['delta'][:, k] + w*data['delta'][:, k+1]) for w in (sub/2, sub/2+.25, sub/2+.5)]
                k1 = f(x, a[0], b[0])
                k2 = f([s + h/2*d for s, d in zip(x, k1)], a[1], b[1])
                k3 = f([s + h/2*d for s, d in zip(x, k2)], a[1], b[1])
                k4 = f([s + h*d for s, d in zip(x, k3)], a[2], b[2])
                x = [np.clip(np.nan_to_num(s + h/6*(e1+2*e2+2*e3+e4)), -20, 20)
                     for s, e1, e2, e3, e4 in zip(x, k1, k2, k3, k4)]
    return out


def score(params, data, raw):
    e = rollout(params, data, raw)[0] - data['y']
    rmse = np.sqrt(np.mean(e**2, axis=(0, 1)))
    return dict(vx=float(rmse[0]), vy=float(rmse[1]), r=float(rmse[2]),
                loss=float(np.mean((e/SCALE)**2)))


def fit_tyres(raw, data, start, prior, sigma, max_nfev=30):
    """Regularised log-scale fit. Parameters the data cannot see stay at the prior.

    One extra unknown scales the steering map: extrapolating slip to zero leaves it a few % uncertain.
    """
    from scipy.optimize import least_squares
    idx = np.array([PARAM_NAMES.index(n) for n in sigma])
    sig = np.array(list(sigma.values()) + [0.15])
    M, T = data['ws'].shape
    pick = slice(5, None, 5)
    # 한 창은 채널마다 독립 관측 1개로 본다
    w = 1/(SCALE*math.sqrt(len(range(*pick.indices(T)))))

    def full(q):
        q = np.atleast_2d(q)
        out = np.repeat(prior[None], len(q), 0)
        out[:, idx] = prior[idx]*np.exp(q[:, :-1])
        return out

    def residuals(q):
        q = np.atleast_2d(q)
        e = ((rollout(full(q), data, raw, np.exp(q[:, -1])) - data['y'])[:, :, pick]*w).reshape(len(q), -1)
        e = np.sign(e)*np.sqrt(np.log1p(e**2))             # Cauchy: 추적 튐과 충돌에 둔감
        return np.c_[e, q/sig]

    def jacobian(q):
        eps = 1e-4
        e = residuals(np.r_[q[None], q[None] + eps*np.eye(len(q))])
        return ((e[1:] - e[0])/eps).T

    q0 = np.r_[np.clip(np.log(start[idx]/prior[idx]), -1.9, 1.9), 0.]
    fit = least_squares(lambda q: residuals(q)[0], q0, jacobian, bounds=(-2, 2), max_nfev=max_nfev,
                        x_scale=sig)
    cov = np.linalg.inv(fit.jac.T @ fit.jac)
    known = {n: float(math.sqrt(cov[i, i])/sig[i]) for i, n in enumerate(sigma)}
    return full(fit.x)[0], known, float(np.exp(fit.x[-1]))


def servo_response(raw, params, wins, steer, delays, rates):
    parts = {id(p): p for p, _ in wins}
    n, best = int(HORIZON/DT), None
    turning = [(p, i) for p, i in wins if np.ptp(p['steer'][i:i+n//2]) > 0.1]
    if len(turning) < 8:
        return None
    turning = choose(turning, 200)
    for delay in delays:
        for rate in rates:
            angles = {k: road_angle(p, steer, delay, rate) for k, p in parts.items()}
            data = stack(turning, angles)
            e = (rollout(params, data, raw)[0] - data['y'])/SCALE
            cost = float(np.mean(np.log1p(e[..., 1:]**2)))
            if best is None or cost < best[0]:
                best = cost, float(delay), float(rate)
    return dict(delay=best[1], rate=best[2], windows=len(turning))


# ── 전체 ────────────────────────────────────────────────────────────────
def identify(site, train, valid, rear_slip_fix=False, say=print, limit=400):
    raw, notes, inertia_known = base_car(site)
    raw['rear_slip_fix'] = bool(rear_slip_fix)
    L, lr = raw['geometry']['wheelbase'], raw['geometry']['lr']
    train, valid = load_runs(train), load_runs(valid)
    if not train or not valid:
        raise ValueError('학습용 기록과 검증용(tag: valid) 기록이 각각 필요합니다')

    say('1/5 마커 보정과 속도 환산')
    cal = calibrate(train)
    if not cal['pushed']:
        notes.append('손으로 민 기록(push)이 없어 마커 앞뒤 오프셋이 수 cm 틀릴 수 있음')
    train = [r for r in train if not r.pushed]
    to_cog(train + valid, cal, lr)
    say('2/5 조향 맵')
    steer = steering_map(train, L, lr)
    say('3/5 바퀴 속도 응답')
    wheel = wheel_response(train)

    prior = Car(raw).p_dyn
    sigma = {n: 0.6 for n in FREE}
    sigma.update(Cd0=0.3, Cd1=0.3, Cd2=0.3, I_z=0.3)
    if inertia_known:
        del sigma['I_z']
    every, held = windows(train), windows(valid)
    if len(every) < 60 or len(held) < 20:
        raise ValueError(f'1초 창 부족: 학습 {len(every)} (60 이상), 검증 {len(held)} (20 이상)')
    wins = choose(every, limit)
    angle = raw['actuators']['measured']
    servo = dict(delay=angle['steer_delay'], rate=angle['steer_rate_limit'], windows=0)

    def data(w):
        return stack(w, {id(p): road_angle(p, steer, servo['delay'], servo['rate']) for p, _ in w})

    say(f'4/5 타이어 1차 (1초 창 {len(wins)}개)')

    def tyres(start, evals):
        fitted, known, scale = fit_tyres(raw, data(wins), start, prior, sigma, evals)
        steer['map_act'] = [round(a*scale, 4) for a in steer['map_act']]
        steer['bias'] *= scale
        return fitted, known

    params, known = tyres(prior, 12)
    say('5/5 서보 응답과 타이어 최종')
    for delays, rates in ((np.arange(0, .13, .02), (1.5, 2.2, 3, 4, 6, 9)), (None, None)):
        if delays is None:
            delays = np.clip(servo['delay'] + np.array([-.01, 0, .01]), 0, None)
            rates = servo['rate']*np.array([.75, .87, 1, 1.15, 1.35])
        found = servo_response(raw, params, every, steer, delays, rates)
        if found is None:
            notes.append('조향 계단 부족. 서보 지연·속도는 다른 차 값 유지')
        else:
            servo = found
        params, known = tyres(params, 20)
        if found is None:
            break

    check = data(held)
    reference = Car(yaml.safe_load(CAR.read_text(encoding='utf8'))).p_dyn.copy()
    reference[1] = lr
    result = dict(calibration=cal, steering=steer, wheel=wheel, servo=servo,
                  validation=dict(before=score(reference, check, raw), after=score(params, check, raw),
                                  windows=len(held)),
                  parameters={n: dict(value=float(params[i]), prior=float(prior[i]),
                                      uncertainty_vs_prior=known.get(n))
                              for i, n in enumerate(PARAM_NAMES) if n in sigma},
                  notes=notes, train=[r.path.name for r in train], valid=[r.path.name for r in valid],
                  ay_max=float(max(np.percentile(np.abs(p['vx']*p['r']), 99) for r in train for p in r.parts)))
    if result['ay_max'] < 3.0:
        notes.append(f"횡가속 상위 1%가 {result['ay_max']:.1f} m/s². 한계 데이터가 없어 타이어 D는 믿기 어려움")
    if wheel['start_delay'] and wheel['start_delay'] > .2:
        notes.append(f"정지 출발은 0.6 m/s까지 {wheel['start_delay']:.2f}초 걸림. 시뮬레이터에는 이 지연이 없음")
    weak = [n for n, k in known.items() if k > 0.7]
    if weak:
        notes.append('데이터로 정해지지 않아 사전값에 가까운 계수: ' + ', '.join(weak))
    if abs(steer['bias']) > 0.02:
        notes.append(f"조향 중립이 {steer['bias']:+.3f} rad 치우침. 서보 중립을 고치면 조향 기록을 다시 받을 것")
    return result, candidate(raw, params, result)


def candidate(raw, params, result):
    out = copy.deepcopy(raw)
    num = [float(f'{v:.6g}') for v in params]
    out['vehicle_params'], out['tire_front'], out['tire_rear'] = num[:10], num[10:20], num[20:]
    out['vehicle_params'][1] = out['geometry']['lr']
    s, w, d = result['steering'], result['wheel'], result['servo']
    out['steering'].update(map_cmd=s['map_cmd'], map_act=s['map_act'],
                           max_cmd=s['map_cmd'][-1], max_actual=s['map_act'][-1])
    out['actuators']['measured'].update(
        steer_delay=round(d['delay'], 3), steer_rate_limit=round(d['rate'], 2), steer_tau=0.0,
        wheel_delay=round(w['delay'], 3), wheel_speed_tau=round(w['tau'], 3),
        wheel_acc_max=round(w['acc'], 2), wheel_dec_max=round(w['dec'], 2),
        wheel_speed_scale=round(w['scale'], 4))
    # MPC 모델은 1차 지연뿐이다. 순수 지연과 0.35 rad 이동 시간의 절반을 시정수로 근사한다
    out['actuators']['mpc'].update(steering_tau=round(d['delay'] + .35/(2*d['rate']), 3),
                                   wheel_speed_tau=round(w['tau'] + w['delay'], 3),
                                   ws_dec_max=round(min(w['dec'], 6.0), 2))
    return out


def report(result):
    c, s, w, d, v = (result[k] for k in ('calibration', 'steering', 'wheel', 'servo', 'validation'))
    lines = [
        f"마커→뒤축  offset_x {c['offset_x']:+.4f}  offset_y {c['offset_y']:+.4f} m  "
        f"yaw_offset {c['yaw_offset']:+.4f} rad",
        f"ERPM 환산  {c['erpm_per_mps']:.0f} erpm/(m/s)",
        '조향 맵    ' + '  '.join(f'{a:.2f}→{b:.3f}' for a, b in zip(s['map_cmd'], s['map_act']))
        + f" rad, 중립 치우침 {s['bias']:+.4f}",
        f"바퀴       지연 {w['delay']*1e3:.0f} ms, τ {w['tau']:.3f} s, 가속 {w['acc']:.1f} / 감속 {w['dec']:.1f} m/s², "
        f"속도비 {w['scale']:.3f} (RMSE {w['rmse']:.3f})",
        f"서보       지연 {d['delay']*1e3:.0f} ms, {d['rate']:.1f} rad/s",
        f"검증 1초 예측 RMSE (창 {v['windows']}개)      vx      vy      r      손실"]
    lines += [f"  {name}  {e['vx']:.3f}  {e['vy']:.3f}  {e['r']:.3f}  {e['loss']:.3f}"
              for name, e in (('다른 차 계수', v['before']), ('1호차 동정  ', v['after']))]
    return '\n'.join(lines + ['주의: ' + n for n in result['notes']])


def fit_command(site, rear_slip_fix=False):
    train, valid = [], []
    for path in recordings(site):
        meta = json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
        tag = meta.get('tag')
        if tag and tag != 'check':
            (valid if tag == 'valid' else train).append(path)
    result, car = identify(site, train, valid, rear_slip_fix, say=lambda m: print(m, flush=True))
    folder = Path(site['output_dir']).expanduser() / f'fit_{datetime.now():%Y%m%d_%H%M%S}'
    folder.mkdir(parents=True)
    text = report(result)
    (folder / 'report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    (folder / 'report.txt').write_text(text + '\n', encoding='utf8')
    header = (f'# 1호차 동정 결과 {datetime.now():%Y-%m-%d %H:%M}. python3 -m jetson fit이 생성.\n'
              '# 측정하지 않은 항목(ocp, timing, lidar 등)은 car.yaml에서 복사했다.\n')
    (folder / 'car1.yaml').write_text(header + yaml.safe_dump(car, allow_unicode=True, sort_keys=False),
                                      encoding='utf8')
    print(text)
    print('저장', folder)
    return folder


def apply_command(site, folder=None, force=False):
    """Install a validated fit as the simulator's car1. car.yaml is left alone."""
    fits = sorted(Path(site['output_dir']).expanduser().glob('fit_*/car1.yaml'))
    source = Path(folder).expanduser() / 'car1.yaml' if folder else (fits[-1] if fits else None)
    if source is None or not source.exists():
        raise ValueError('동정 결과가 없습니다. 먼저 python3 -m jetson fit')
    v = json.loads((source.parent / 'report.json').read_text(encoding='utf8'))['validation']
    if v['after']['loss'] >= v['before']['loss'] and not force:
        raise ValueError(f"검증 손실이 줄지 않았습니다 ({v['before']['loss']:.3f} → {v['after']['loss']:.3f}). "
                         '적용하지 않았습니다')
    target = CAR.with_name('car1.yaml')
    if target.exists():
        target.replace(target.with_suffix('.yaml.bak'))
    target.write_text(source.read_text(encoding='utf8'), encoding='utf8')
    print('적용', source.parent.name, '→', target)
    return target
