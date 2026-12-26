"""MPC의 계획과 같은 시점의 관측, 시뮬레이터에서 실현된 한 스텝을 기록한다."""
import argparse
import json
import math
import os
from pathlib import Path
import time
from uuid import uuid4

import numpy as np

from .env import YaxRaceEnv
from . import map_labels, random_map
from .params import DEFAULT_YAML
from .track import wrap


def make_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--track', default='o_track', help='트랙 이름, CSV, 맵 NPZ 또는 random')
    ap.add_argument('--map-seed', type=int, help='random의 맵 시드. 생략하면 --seed 사용')
    random_map.map_arguments(ap)
    ap.add_argument('--episodes', type=int, default=1)
    ap.add_argument('--laps', type=float, default=1.0, help='에피소드당 목표 랩 수')
    ap.add_argument('--max-steps', type=int, help='에피소드당 최대 스텝 수')
    ap.add_argument('--fixed-start', action='store_true', help='s=0 m, vx=0.5 m/s에서 출발')
    ap.add_argument('--v-max', type=float, default=2.0)
    ap.add_argument('--wall-margin', type=float, default=0.16, help='MPC 트랙 경계 여유 폭 [m]')
    ap.add_argument('--N', type=int, default=40, help='MPC 예측 스텝 수 (2 이상)')
    ap.add_argument('--domain-rand', action='store_true', help='에피소드마다 차량 파라미터 변경')
    ap.add_argument('--exec-noise', type=float, default=0.0, help='실행 행동에만 추가하는 잡음의 표준편차 (정규화 단위)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='teacher_data.npz')
    ap.add_argument('--html', help='재생 화면을 저장할 HTML 경로')
    ap.add_argument('--live', action='store_true', help='수집 중 브라우저에서 주행 상황을 표시하고 HTML도 저장')
    ap.add_argument('--no-browser', action='store_true', help='브라우저 자동 실행 끄기')
    return ap


def metadata(env, args):
    """트랙 CSV나 차량 설정이 바뀌어도 같은 주행을 표시할 수 있게 저장한다."""
    track = env.track
    data = dict(schema_version=2, dt=env.dt, track_length=track.length,
                car_name=Path(os.environ.get('YAX_CAR') or DEFAULT_YAML).stem,
                car_json=json.dumps(env.base_car.raw, ensure_ascii=False),
                actuator=env.actuator, crash_margin=env.crash_margin,
                lidar_angles=env.lidar.angles.astype(np.float32), lidar_noise=env.lidar.noise_std,
                lidar_mount_x=env.lidar.mount_x, lidar_mount_y=env.lidar.mount_y)
    data.update(random_map.map_fields(track))
    data.update(map_labels.metadata(track))
    data.update(track=str(args.track), N=args.N,
                args_json=json.dumps(vars(args), ensure_ascii=False, default=str))
    return {k: np.asarray(v) for k, v in data.items()}


def _plan(mpc, x, track, n):
    start = time.perf_counter()
    try:
        u, info = mpc.solve(x)
    except RuntimeError as exc:
        # IPOPT가 디버그 해조차 반환하지 못한 경우에도 실패 시점을 보존한다.
        u = np.full(2, np.nan)
        info = dict(ok=False, stats=str(exc)[:256], X=np.full((9, n + 1), np.nan), U=np.full((2, n), np.nan))
    elapsed = (time.perf_counter() - start) * 1000
    # solver는 [변수, 예측 스텝], 로그는 [예측 스텝, 변수].
    states, actions = np.asarray(info['X']).T, np.asarray(info['U']).T
    if states.shape != (n + 1, 9) or actions.shape != (n, 2):
        raise ValueError('MPC 예측 배열의 크기가 N과 일치하지 않습니다.')
    s, lateral, heading = states[:, :3].T
    with np.errstate(invalid='ignore'):
        px, py = track.xy(s, lateral)
        poses = np.column_stack((px, py, wrap(track.heading_at(s) + heading)))
    return dict(u=np.asarray(u), ok=bool(info['ok']), solver_status=str(info.get('stats') or ''),
                solve_ms=elapsed, mpc_x=states, mpc_u=actions, mpc_pose=poses)


def _transition(env, obs, mpc, args, rng, previous, step, labeler):
    x = env.plant.x.copy()
    pose = np.asarray(env.plant.pose())
    li = obs['lidar']
    row = _plan(mpc, x, env.track, args.N)
    row.update(labeler.at(x, pose, env.lidar))
    u = row['u']
    finite = all(np.isfinite(a).all() for a in (x, pose, li, obs['state'], u, row['mpc_x'],
                                                 row['mpc_u'], row['mpc_pose']))
    # 실패 시 디버그 해를 실행하거나 정답으로 쓰지 않는다. 마지막 전이는 정지 명령으로 기록한다.
    reason = ''
    if not row['ok']:
        reason = 'solver_failure'
    elif not finite:
        reason = 'nonfinite'
    if reason:
        act = env.u_to_action(np.zeros(2))
    else:
        act = env.u_to_action(u)
        if args.exec_noise:
            act += rng.normal(0, args.exec_noise, 2)
    next_obs, _, collision, truncated, info = env.step(act)
    x_next = env.plant.x.copy()
    pose_next = np.asarray(env.plant.pose())
    if not np.isfinite(x_next).all() or not np.isfinite(pose_next).all():
        reason = 'nonfinite'
    if not reason:
        if collision:
            reason = 'collision'
        elif info['lap_progress'] >= args.laps:
            reason = 'lap'
        elif truncated:
            reason = 'max_steps'
    # 차체 좌표계의 횡가속도 근사값 (이 전이의 평균). 학생 입력으로 사용하면 미래 정보가 섞인다.
    ay = (x_next[4] - x[4]) / env.dt + (x[3] * x[5] + x_next[3] * x_next[5]) / 2
    row.update(step=step, t=step * env.dt, x=x, pose=pose, lidar=li[:-3], ws=li[-3],
               r=li[-2], delta=li[-1], state=obs['state'], slip_angle=np.arctan2(x[4], x[3]),
               u_cmd=np.array([u[0], env.car.steer_actual_to_cmd(u[1])]),
               prev_u_exec=previous, has_prev=step > 0, u_exec=info['u'],
               x_next=x_next, pose_next=pose_next, ay=ay, progress_m=info['s'],
               collision=bool(collision), done=bool(reason), end_reason=reason,
               valid=reason in ('', 'lap', 'max_steps'))
    return row, next_obs


def collect(args, on_step=None, *, mpc_factory=None):
    """에피소드별 수집. on_step(env, row)는 step 후 호출되며 row의 t는 실행 직전 시각이다."""
    if args.N < 2 or args.episodes < 1 or args.seed < 0:
        raise ValueError('N은 2 이상, 에피소드는 1 이상, 시드는 0 이상이어야 합니다.')
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError('max-steps는 1 이상이어야 합니다.')
    if not all(map(math.isfinite, (args.laps, args.v_max, args.wall_margin, args.exec_noise))) or (
            args.laps <= 0 or args.v_max <= 0 or args.wall_margin < 0 or args.exec_noise < 0):
        raise ValueError('랩 수와 속도는 양수, 경계 여유와 실행 잡음은 0 이상의 유한한 값이어야 합니다.')
    if mpc_factory is None:
        from .mpc.ipopt_mpc import IpoptMPC
        mpc_factory = IpoptMPC
    track = args.track
    if track == 'random':
        track = random_map.from_args(args, args.seed if args.map_seed is None else args.map_seed)
    elif (args.map_seed is not None or args.shape != 'random' or args.obstacles is not None
          or args.protrusions is not None or args.roughness != 1.):
        raise ValueError('맵 생성 옵션은 --track random과 함께 지정하세요.')
    env = YaxRaceEnv(track=track, obs='both', v_max=args.v_max, domain_rand=args.domain_rand,
                     seed=args.seed, start='fixed' if args.fixed_start else 'random')
    labeler = map_labels.MapLabeler(env.track)
    if env.track.map_info is not None:
        if np.min(env.track.plan_left + env.track.plan_right) <= 2 * args.wall_margin:
            raise ValueError('MPC 통로에 비해 --wall-margin이 너무 큽니다.')
        print(f"맵 시드 {env.track.map_info['seed']} · {env.track.map_info['shape']} · "
              f"{env.track.length:.2f} m · 장애물 {len(env.track.obstacles)}개", flush=True)
    # 정체 시 무한 수집 방지. 기본은 최고 속도 주행 시간의 5배, 최소 60초.
    max_seconds = max(60., 5 * env.track.length * args.laps / args.v_max)
    env.max_steps = args.max_steps or math.ceil(max_seconds / env.dt)
    mpc = mpc_factory(env.base_car, env.track, N=args.N, v_max=args.v_max, wall_margin=args.wall_margin)
    rng = np.random.default_rng(args.seed + 1)
    data = metadata(env, args)
    # 같은 시드로 재수집한 경우에도 은닉 상태를 원본 로그와 연결할 수 있게 한다.
    data['run_id'] = np.asarray(uuid4().hex)
    data['x_names'] = np.array(['s', 'n', 'mu', 'vx', 'vy', 'r', 'friction', 'ws', 'delta'])
    data['u_names'] = np.array(['ws_ref', 'delta_ref'])
    samples, randomization = {}, []
    started = time.perf_counter()
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        mpc.reset()
        previous = np.zeros(2)
        randomization.append(json.dumps(getattr(env, 'rand_sample', {})))
        for step in range(env.max_steps):
            row, obs = _transition(env, obs, mpc, args, rng, previous, step, labeler)
            row['ep'] = ep
            previous = row['u_exec']
            for key, value in row.items():
                samples.setdefault(key, []).append(value)
            if on_step:
                on_step(env, row)
            if row['done']:
                break
            if (step + 1) % 50 == 0:
                print(f"ep {ep} · {step + 1} 스텝 · {row['progress_m']:.2f} / "
                      f"{args.laps * env.track.length:.2f} m · MPC {row['solve_ms']:.1f} ms", flush=True)
        print(f"ep {ep} · {row['end_reason']} · {step + 1} 스텝 · {(step + 1) * env.dt:.3f} s 주행 · "
              f"누적 {time.perf_counter() - started:.1f} s", flush=True)
    data['randomization_json'] = np.asarray(randomization)
    # 여러 바퀴를 기록해도 원본 배열과 변환본 전체를 동시에 보관하지 않는다.
    for key in list(samples):
        values = samples.pop(key)
        dtype = np.float32 if key != 't' and np.asarray(values[0]).dtype.kind == 'f' else None
        data[key] = np.asarray(values, dtype=dtype)
    return data
