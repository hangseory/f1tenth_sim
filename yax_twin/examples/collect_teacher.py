#!/usr/bin/env python3
"""
collect_teacher.py — MPC teacher 로 주행하며 E2E 학생 학습 데이터를 쌓는다.

    python3 examples/collect_teacher.py --track o_track --laps 2 --v-max 2.0 --out data/teacher_o.npz
    python3 examples/collect_teacher.py --track comp1_track --episodes 5 --domain-rand --exec-noise 0.1

  기록 (스텝마다, dt 0.033 s):
    lidar   (T, 1081)  라이다 (실차 UST-10LX 와 같은 각도 배열, 노이즈 σ 3 cm)
    ws, r, delta       바퀴 속도·요레이트·조향 상태 (실차 센서로 얻는 값)
    state   (T, 9+K)   특권 관측 (env.state_obs)
    x       (T, 9)     Frenet 전체 상태
    pose    (T, 3)     무게중심 전역 (X, Y, ψ)
    u       (T, 2)     teacher 정답 [ws_ref m/s, 실제 조향 rad]   ← 학생 라벨
    u_cmd   (T, 2)     같은 값을 서보 명령 단위로 [ws_ref, steer_cmd]
    u_exec  (T, 2)     실제로 차에 낸 값 (--exec-noise 가 있으면 라벨과 다르다)
    ep, ok             에피소드 번호, 풀이 성공

  --exec-noise σ : 실행 행동에만 노이즈를 섞고 라벨은 teacher 그대로 (DART). 학생이 경로를 벗어났을 때
                   돌아오는 법을 배울 데이터가 생긴다. 0 이면 순수 teacher 궤적만.
  teacher 는 IPOPT 참조 MPC 라 스텝당 ~0.3–0.5 s 다. 한 바퀴 (O자) 에 1~2 분.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from yax_twin.env import YaxRaceEnv  # noqa: E402
from yax_twin.mpc.ipopt_mpc import IpoptMPC  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--track', default='o_track')
    ap.add_argument('--episodes', type=int, default=1)
    ap.add_argument('--laps', type=float, default=1.0, help='에피소드당 바퀴 수')
    ap.add_argument('--v-max', type=float, default=2.0)
    ap.add_argument('--wall-margin', type=float, default=0.16,
                    help='MPC 경계 여유 (벽 − 이 값). env 충돌 기준(반폭 0.135) 보다 커야 한다. 대회장 실차 0.22')
    ap.add_argument('--N', type=int, default=40)
    ap.add_argument('--domain-rand', action='store_true')
    ap.add_argument('--exec-noise', type=float, default=0.0, help='실행 행동 노이즈 σ (정규화 단위)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='teacher_data.npz')
    a = ap.parse_args()

    env = YaxRaceEnv(track=a.track, obs='both', v_max=a.v_max, domain_rand=a.domain_rand,
                     seed=a.seed, max_time=1e9)
    rng = np.random.default_rng(a.seed + 1)
    # teacher 는 공칭 차 모델을 쓴다 (도메인 랜덤화된 차를 모른다 = 실차와 같은 상황)
    mpc = IpoptMPC(env.base_car, env.track, N=a.N, v_max=a.v_max, wall_margin=a.wall_margin)
    rec = {k: [] for k in ['lidar', 'ws', 'r', 'delta', 'state', 'x', 'pose', 'u', 'u_cmd', 'u_exec', 'ep', 'ok']}
    t_all = time.perf_counter()
    for ep in range(a.episodes):
        obs, _ = env.reset(seed=a.seed + ep)
        mpc.reset()
        target = a.laps * env.track.length
        steps = 0
        while True:
            x = env.plant.x.copy()
            u, info = mpc.solve(x)
            act = env.u_to_action(u)
            if a.exec_noise > 0:
                act = act + rng.normal(0, a.exec_noise, 2)
            li = obs['lidar']
            rec['lidar'].append(li[:-3])
            rec['ws'].append(li[-3]); rec['r'].append(li[-2]); rec['delta'].append(li[-1])
            rec['state'].append(obs['state']); rec['x'].append(x); rec['pose'].append(env.plant.pose())
            rec['u'].append(u); rec['u_cmd'].append([u[0], float(env.car.steer_actual_to_cmd(u[1]))])
            rec['u_exec'].append(env.action_to_u(act)); rec['ep'].append(ep); rec['ok'].append(info['ok'])
            obs, rew, term, trunc, inf = env.step(act)
            steps += 1
            if term:
                mpc.reset()
                print(f'  ep {ep}: 충돌 at {inf["s"]:.2f} m — 에피소드 끝')
                break
            if inf['s'] >= target:
                break
        print(f'ep {ep}: {steps} 스텝, {steps * env.dt:.1f} s 주행, 누적 {time.perf_counter() - t_all:.0f} s')
    out = {k: np.asarray(v, dtype=np.float32 if k not in ('ep', 'ok') else None) for k, v in rec.items()}
    out['lidar_angles'] = env.lidar.angles.astype(np.float32)
    out['dt'] = env.dt
    out['track'] = a.track
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f'저장: {a.out}  ({len(out["u"])} 샘플, 풀이 실패 {int((~out["ok"].astype(bool)).sum())})')


if __name__ == '__main__':
    main()
