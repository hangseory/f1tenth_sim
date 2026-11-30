"""
formulation — 실차 HyperMPC 의 OCP 정식화 (비용·정규항·제약) 를 솔버와 무관한 CasADi 식으로.

  원본: mlcs_mpc/hypermpc/offline_ocp.py build_ocp() (cost='author', track_hard=true, bounds_param=true).
  acados 로 풀든 (acados_ocp.py), ipopt 로 풀든 (ipopt_mpc.py), RL 보상으로 쓰든 이 식이 기준이다.

■ 변수

    x = [s, n, mu, vx, vy, r, friction, ws, delta]     u = [ws_ref, delta_ref]
    p = [p_dyn(30), kappa, n_lo, n_hi (, 앞끝 lo/hi, 뒤끝 lo/hi)]   스테이지마다 다르게 넣는다

■ 스테이지 비용 (저자 casadi_car_model.py, cost='author')

    ℓ = −s                                           진행 (종단까지 합쳐 '멀리 가라')
        + q_beta · (β_kin − β_dyn)²                  정규항 ① 슬립각: β_kin = atan(δ·0.15/0.33), β_dyn = atan(vy/vx)
        + q_n · n² + q_mu · mu²                      선 근처·정렬 (작은 값, 사실상 정규항)
        + q_slip · (ws − vx)²                        정규항 ② 슬립률 — 바퀴가 차체보다 너무 빨리/느리게 돌지 않게
        [+ 배리어(w − n) + 배리어(w + n)]            track_hard=false 일 때만, 배리어(h) = log(1 + e^(−λh))
        + q_speed_diff · (ws_ref − ws)²              정규항 ③ 바퀴 명령 변화 (액추에이터 상태 대비)
        + q_delta · (delta_ref − delta)²             정규항 ④ 조향 명령 변화
    ℓ_N = q_e_scaler · (공통항 + q_mu_e · mu²)

  ★ −s 는 '절대 진행거리' 라 매 주기 x0 의 s 를 0 근처로 두고 푸는 것이 실차 방식이다 (값만 이동, 해 같음).
  ★ β_kin 의 0.15/0.33 은 저자 차의 lr/L 하드코딩이다. 실차 코드도 그대로 쓴다 (우리 lr/L = 0.466 과 다름).

■ 제약

    입력     min_ws_ref ≤ ws_ref ≤ v_max,   |delta_ref| ≤ max_actual (0.378)
    트랙     n_lo ≤ n ≤ n_hi            (스테이지 1..N, L1+L2 슬랙: track_slack, ×0.1)
    헤딩 끝  (wall_heading > 0) 앞끝 n + Lf·sin μ, 뒤끝 n − Lr·sin μ 도 같은 경계
    바퀴     −ws_dec_max·τ_ws ≤ ws_ref − ws ≤ ws_acc_max·τ_ws   (11-30: 감속 6 m/s², 가속 끔, τ 0.15)
    초기값   x_0 = x̂ (지금 상태, vx·ws 는 v_floor 이상)
"""
from dataclasses import dataclass

import casadi as cs
import numpy as np

from .. import dynamics as D

NX, NU, NP_DYN = 9, 2, 30


@dataclass
class Formulation:
    x: cs.MX
    u: cs.MX
    p: cs.MX
    f_expl: cs.MX           # 연속 xdot
    stage_cost: cs.MX
    terminal_cost: cs.MX
    h: cs.MX                # h(x, p) ≥ 0 (슬랙 허용) — 트랙 경계
    nh: int
    lbu: np.ndarray
    ubu: np.ndarray
    cfg: dict
    n_bound_params: int
    g_ws: object = None     # ws_ref − ws (바퀴 가감속 제약 식, 없으면 None)
    lg_ws: float = -np.inf
    ug_ws: float = np.inf

    def functions(self):
        """수치 계산용 casadi Function 묶음."""
        return dict(
            f=cs.Function('f', [self.x, self.u, self.p], [self.f_expl]),
            l=cs.Function('l', [self.x, self.u, self.p], [self.stage_cost]),
            lN=cs.Function('lN', [self.x, self.p], [self.terminal_cost]),
            h=cs.Function('h', [self.x, self.p], [self.h]),
            g_ws=(cs.Function('g_ws', [self.x, self.u], [self.g_ws]) if self.g_ws is not None else None),
        )

    @property
    def np_total(self):
        return NP_DYN + 1 + self.n_bound_params


def default_cfg(car):
    """car.yaml 의 ocp 섹션 + 액추에이터 시정수 (MPC 모델)."""
    c = dict(car.ocp)
    a = car.actuators['mpc']
    c['steering_tau'] = a['steering_tau']
    c['wheel_speed_tau'] = a['wheel_speed_tau']
    c['ws_acc_max'] = a.get('ws_acc_max', 0.0)
    c['ws_dec_max'] = a.get('ws_dec_max', 0.0)
    c['max_steer_ref'] = car.steering['max_actual']
    c['mass'], c['L'], c['g'] = car.mass, car.L, car.g
    c['rear_slip_fix'] = car.rear_slip_fix
    return c


def build(car, **overrides):
    cfg = default_cfg(car)
    cfg.update(overrides)

    x = cs.MX.sym('x', NX)
    u = cs.MX.sym('u', NU)
    nb = 6 if cfg.get('wall_heading', 0.0) > 0 else 2
    if not cfg['track_hard']:
        nb = 0
    p = cs.MX.sym('p', NP_DYN + 1 + nb)
    p_dyn, kappa, pb = p[:NP_DYN], p[NP_DYN], p[NP_DYN + 1:]
    s, n, mu, vx, vy, r, fric, ws, delta = (x[i] for i in range(NX))
    ws_ref, delta_ref = u[0], u[1]

    f = D.frenet_rhs(x, u, p_dyn, kappa, cfg['mass'], cfg['steering_tau'], cfg['wheel_speed_tau'],
                     cfg['L'], cfg['g'], cfg['rear_slip_fix'])

    # ── 비용 ──
    beta_kin = cs.atan(delta * 0.15 / 0.33)
    beta_dyn = cs.atan(vy / vx)
    common = (-s + cfg['q_beta'] * (beta_kin - beta_dyn) ** 2
              + cfg['q_n'] * n ** 2 + cfg['q_mu'] * mu ** 2
              + cfg['q_slip'] * (ws - vx) ** 2)
    if not cfg['track_hard']:
        lam, w = cfg['barrier_lambda'], cfg['track_width_fixed']
        bar = lambda h: cs.log(1 + cs.exp(-lam * h))  # noqa: E731
        common = common + bar(w - n) + bar(w + n)
    stage = common + cfg['q_speed_diff'] * (ws_ref - ws) ** 2 + cfg['q_delta'] * (delta_ref - delta) ** 2
    terminal = cfg['q_e_scaler'] * (common + cfg['q_mu_e'] * mu ** 2)

    # ── 트랙 경계 h ≥ 0 ──
    rows = []
    if cfg['track_hard']:
        rows = [n - pb[0], pb[1] - n]
        if nb == 6:
            Lf, Lr = cfg['wall_heading'], cfg['wall_heading_r']
            hf, hr = n + Lf * cs.sin(mu), n - Lr * cs.sin(mu)
            rows += [hf - pb[2], pb[3] - hf, hr - pb[4], pb[5] - hr]
    h = cs.vertcat(*rows) if rows else cs.MX.zeros(0)

    # ── 바퀴 가감속 한계 (offline_ocp ws_acc_max/ws_dec_max, 스테이지 0..N-1, 하드) ──
    #    ws' = (ws_ref − ws)/τ ∈ [−a_dec, a_acc]  ⇔  −a_dec·τ ≤ ws_ref − ws ≤ a_acc·τ
    tau = cfg['wheel_speed_tau']
    a_acc, a_dec = cfg.get('ws_acc_max', 0.0), cfg.get('ws_dec_max', 0.0)
    g_ws, lg, ug = None, -np.inf, np.inf
    if a_acc > 0 or a_dec > 0:
        g_ws = ws_ref - ws
        lg = -a_dec * tau if a_dec > 0 else -np.inf
        ug = a_acc * tau if a_acc > 0 else np.inf

    return Formulation(
        x=x, u=u, p=p, f_expl=f, stage_cost=stage, terminal_cost=terminal, h=h, nh=len(rows),
        lbu=np.array([cfg['min_ws_ref'], -cfg['max_steer_ref']]),
        ubu=np.array([cfg['v_max'], cfg['max_steer_ref']]),
        cfg=cfg, n_bound_params=nb, g_ws=g_ws, lg_ws=lg, ug_ws=ug)


# ──────────────────────────────────────────────────────────────────────────
#  스테이지 파라미터 만들기 (실차 노드·워커가 매 주기 하는 일)
# ──────────────────────────────────────────────────────────────────────────
def wall_bounds(N, lo, hi, n0, relax=10):
    """스테이지 1..N 경계. 지금 n0 가 밖이면 relax 스테이지 동안 n0 에서 경계로 줄인다 (offline_ocp 그대로)."""
    lo, hi = np.asarray(lo, float)[1:N + 1].copy(), np.asarray(hi, float)[1:N + 1].copy()
    bad = lo > hi
    lo[bad] = hi[bad] = 0.5 * (lo[bad] + hi[bad])
    f = np.clip(1.0 - np.arange(1, N + 1) / relax, 0.0, 1.0)
    return lo + np.minimum(n0 - lo, 0.0) * f - 1e-3, hi + np.maximum(n0 - hi, 0.0) * f + 1e-3


def stage_params(form, track, x0, s_pred, p_dyn=None, N=None):
    """(N+1, np_total) 스테이지 파라미터.

    s_pred: 스테이지 0..N 의 예상 진행거리 (직전 해, 없으면 x0[0] + vx·k·dt).
    p_dyn:  (30,) 또는 (N+1, 30) — HyperPM 을 쓰면 스테이지마다 다르다.
    """
    cfg = form.cfg
    N = N or cfg['N']
    car_p = np.atleast_2d(p_dyn)
    if car_p.shape[0] == 1:
        car_p = np.repeat(car_p, N + 1, axis=0)
    kap = track.kappa_at(np.asarray(s_pred))
    cols = [car_p, kap[:, None]]
    if form.n_bound_params:
        if cfg['track_bounds'] == 'walls':
            lo, hi = track.bounds_at(np.asarray(s_pred), cfg['wall_margin'])
        else:
            w = cfg['track_width_fixed']
            lo, hi = np.full(N + 1, -w), np.full(N + 1, w)
        sets = [wall_bounds(N, lo, hi, x0[1])]
        if form.n_bound_params == 6:
            Lf, Lr = cfg['wall_heading'], cfg['wall_heading_r']
            sets.append(wall_bounds(N, lo, hi, x0[1] + Lf * np.sin(x0[2])))
            sets.append(wall_bounds(N, lo, hi, x0[1] - Lr * np.sin(x0[2])))
        B = np.column_stack([v for lh in sets for v in lh])
        cols.append(np.vstack([B[:1], B]))
    return np.hstack(cols)
