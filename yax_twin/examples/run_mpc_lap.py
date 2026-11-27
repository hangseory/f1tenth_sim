#!/usr/bin/env python3
"""
run_mpc_lap.py — 참조 MPC 로 한 바퀴 돌고 궤적·속도를 그림으로.

    python3 examples/run_mpc_lap.py --track o_track --v-max 2.0 --out lap.png
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from yax_twin import load_car, Plant, Track  # noqa: E402
from yax_twin.mpc.ipopt_mpc import IpoptMPC  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--track', default='o_track')
    ap.add_argument('--v-max', type=float, default=2.0)
    ap.add_argument('--wall-margin', type=float, default=0.16)
    ap.add_argument('--N', type=int, default=40)
    ap.add_argument('--actuator', default='measured', choices=['measured', 'mpc'])
    ap.add_argument('--out', default='lap.png')
    a = ap.parse_args()

    car = load_car()
    tr = Track.load(a.track)
    mpc = IpoptMPC(car, tr, N=a.N, v_max=a.v_max, wall_margin=a.wall_margin)
    pl = Plant(car, frame='frenet', track=tr, actuator=a.actuator)
    x = pl.reset(s=0.0, vx=0.5)
    P, V, T = [], [], []
    while x[0] < tr.length and pl.t < 60:
        t0 = time.perf_counter()
        u, info = mpc.solve(x)
        T.append(time.perf_counter() - t0)
        x = pl.step(u)
        P.append(pl.pose())
        V.append(x[3])
    P = np.array(P)
    print(f'랩 {pl.t:.2f} s (0.5 m/s 출발), 풀이 중앙 {np.median(T) * 1e3:.0f} ms')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    for sgn, w in ((1, tr.w_left), (-1, tr.w_right)):
        bx, by = tr.xy(tr.s, sgn * w)
        ax.plot(np.r_[bx, bx[0]], np.r_[by, by[0]], 'k-', lw=1)
    sc = ax.scatter(P[:, 0], P[:, 1], c=V, s=6, cmap='viridis')
    fig.colorbar(sc, label='vx [m/s]')
    ax.set_aspect('equal')
    ax.set_title(f'{a.track}  lap {pl.t:.2f} s  v_max {a.v_max}')
    fig.savefig(a.out, dpi=130, bbox_inches='tight')
    print('그림:', a.out)


if __name__ == '__main__':
    main()
