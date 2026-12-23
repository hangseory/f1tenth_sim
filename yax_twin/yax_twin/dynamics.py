"""
dynamics — 우리 차의 연속시간 ODE. numpy 와 CasADi 가 **같은 식 하나**를 쓴다.

■ 무엇을 옮겼나

  실차 HyperMPC (mlcs_mpc/hypermpc/offline_ocp.py) 가 OCP 와 시뮬 '차'(make_plant) 에 쓰는 식:

    · 몸체 동역학   HyperMPC 저자 casadi_car_model_naive.py 의 단일 트랙 + 결합 슬립 Pacejka.
                    식을 그대로 다시 적었다 (파일 복사 아님 — tests/test_equivalence.py 가 원본과
                    값을 대조한다). 바뀐 점은 두 가지뿐:
                      ① 질량을 하드코딩 5.1 대신 인자로. offline_ocp.scale_for_mass 로 환산해 넘기던 것과
                         수학적으로 같다 (항력/m, 타이어힘(∝m)/I_z 만 m 에 걸림).
                      ② 합성 슬립 sqrt 에 1e-12 를 더한다 (슬립 정확히 0 → 0/0 NaN 방지, 실차 코드와 같음).
    · Frenet 운동학 곡률 κ 인 기준선 위 (s, n, μ).
    · 액추에이터    1차 지연 (바퀴 선속도 ws, 조향 δ).

■ 상태 / 입력 / 파라미터

    Frenet (OCP 와 같음)  x = [s, n, mu, vx, vy, r, friction, ws, delta]          9
    Cartesian (E2E/RL용)  x = [X, Y, psi, vx, vy, r, ws, delta]                   8   (마찰은 인자)
    입력                  u = [ws_ref, delta_ref]   바퀴 선속도 명령 m/s, 실제 조향각 명령 rad
    파라미터              p = 30개 (params.PARAM_NAMES)

  vx, vy, r 은 **무게중심** 기준 차체 좌표. ws 는 바퀴 '선속도' [m/s] (각속도 아님).
"""
import math

import numpy as np

from .params import load_car

DEFAULT_WHEELBASE = load_car().L

SLIP_EPS = 1e-12    # 합성 슬립 sqrt 안 (실차 SafeSqrt 와 같은 값)
DIV_EPS = 1e-6      # 슬립 분모 (저자 eps)

# 상태 인덱스
S, N_, MU, VX, VY, R, FRIC, WS, DELTA = range(9)          # Frenet
CX, CY, CPSI, CVX, CVY, CR, CWS, CDELTA = range(8)        # Cartesian


class _NumpyOps:
    sin, cos, atan, sqrt, sign, tan = np.sin, np.cos, np.arctan, np.sqrt, np.sign, np.tan
    pi = math.pi

    @staticmethod
    def stack(*a):
        return np.array(a, dtype=float)


class _CasadiOps:
    def __init__(self):
        import casadi as cs
        self.cs = cs
        self.sin, self.cos, self.atan, self.sqrt = cs.sin, cs.cos, cs.atan, cs.sqrt
        self.sign, self.tan, self.pi = cs.sign, cs.tan, math.pi

    def stack(self, *a):
        return self.cs.vertcat(*a)


NP = _NumpyOps()
_CS = None


def casadi_ops():
    global _CS
    if _CS is None:
        _CS = _CasadiOps()
    return _CS


def ops_for(*xs):
    """인자 중 하나라도 casadi 심볼이면 casadi, 아니면 numpy."""
    for x in xs:
        if type(x).__module__.startswith('casadi'):
            return casadi_ops()
    return NP


# ──────────────────────────────────────────────────────────────────────────
#  타이어
# ──────────────────────────────────────────────────────────────────────────
def pacejka_combined(alpha_rad, kappa_slip, t, ops=NP):
    """결합 슬립 Pacejka (저자 tire_forces_model). 정규화 힘 (Fx, Fy) — Fz·friction 을 곱해 쓴다.

    t = (Sx_p, Alpha_p, By, Cy, Dy, Ey, Bx, Cx, Dx, Ex)
    ★ 저자 식 그대로 Fy 부호를 뒤집어 돌려준다 (−Fy). E 항 부호(− E·(−1)·…)도 그대로다.
    """
    Sx_p, Alpha_p, By, Cy, Dy, Ey, Bx, Cx, Dx, Ex = t
    alpha_deg = alpha_rad * 180.0 / ops.pi
    sx_n = kappa_slip / Sx_p
    al_n = alpha_deg / Alpha_p
    S_res = ops.sqrt(sx_n ** 2 + al_n ** 2 + SLIP_EPS)
    sx_m = S_res * Sx_p
    al_m = S_res * Alpha_p
    Fy = (al_n / S_res) * Dy * ops.sin(Cy * ops.atan(By * al_m - Ey * -1.0 * (By * al_m - ops.atan(By * al_m))))
    Fx = (sx_n / S_res) * Dx * ops.sin(Cx * ops.atan(Bx * sx_m - Ex * -1.0 * (Bx * sx_m - ops.atan(Bx * sx_m))))
    return Fx, -Fy


def tire_quantities(vx, vy, r, friction, ws, delta, p, mass, L=DEFAULT_WHEELBASE, g=9.81,
                    rear_slip_fix=False, ops=None):
    """슬립각·슬립률·타이어 힘. 진단·보상 설계에 쓴다.

    → dict(alpha_f, alpha_r, kappa_f, kappa_r, Fxf, Fyf, Fxr, Fyr, F_drag)
    """
    ops = ops or ops_for(vx, vy, r, ws, delta, p)
    I_z, lr, Cd0, Cd2, Cd1 = p[0], p[1], p[2], p[3], p[4]
    lf = L - lr
    tf = [p[10 + i] for i in range(10)]
    tr = [p[20 + i] for i in range(10)]

    F_drag = Cd0 * ops.sign(vx) + Cd1 * vx + Cd2 * vx * vx
    alpha_f = ops.atan((vy + lf * r) / (vx + DIV_EPS)) - delta
    # ★ 저자 FIXME: 뒷바퀴인데 lf. 동정값이 이 식으로 맞춰져 있어 기본은 그대로
    l_rear = lr if rear_slip_fix else lf
    alpha_r = ops.atan((vy - l_rear * r) / (vx + DIV_EPS))
    # ★ 저자 식: 앞바퀴 접지 속도에 (vy + r·lr) — 그대로 둔다
    v_front = vx * ops.cos(delta) + (vy + r * lr) * ops.sin(delta)
    kappa_f = (ws - v_front) / (v_front + DIV_EPS)
    kappa_r = (ws - vx) / (vx + DIV_EPS)

    fxf, fyf = pacejka_combined(alpha_f, kappa_f, tf, ops)
    fxr, fyr = pacejka_combined(alpha_r, kappa_r, tr, ops)
    Fz_f = mass * g * lr / L
    Fz_r = mass * g * lf / L
    return dict(alpha_f=alpha_f, alpha_r=alpha_r, kappa_f=kappa_f, kappa_r=kappa_r,
                Fxf=Fz_f * fxf * friction, Fyf=Fz_f * fyf * friction,
                Fxr=Fz_r * fxr * friction, Fyr=Fz_r * fyr * friction, F_drag=F_drag)


def body_dynamics(vx, vy, r, friction, ws, delta, p, mass, L=DEFAULT_WHEELBASE, g=9.81,
                  rear_slip_fix=False, ops=None):
    """(vx_dot, vy_dot, r_dot). 단일 트랙, 무게중심 기준. ws·delta 는 액추에이터 '상태'."""
    ops = ops or ops_for(vx, vy, r, ws, delta, p)
    I_z, lr = p[0], p[1]
    lf = L - lr
    t = tire_quantities(vx, vy, r, friction, ws, delta, p, mass, L, g, rear_slip_fix, ops)
    Fxf, Fyf, Fxr, Fyr = t['Fxf'], t['Fyf'], t['Fxr'], t['Fyr']
    sd, cd = ops.sin(delta), ops.cos(delta)
    vx_dot = (Fxr + Fxf * cd - Fyf * sd - t['F_drag']) / mass + vy * r
    vy_dot = (Fxf * sd + Fyr + Fyf * cd) / mass - vx * r
    r_dot = ((Fxf * sd + Fyf * cd) * lf - Fyr * lr) / I_z
    return vx_dot, vy_dot, r_dot


# ──────────────────────────────────────────────────────────────────────────
#  전체 ODE
# ──────────────────────────────────────────────────────────────────────────
def frenet_rhs(x, u, p, kappa, mass, steering_tau, wheel_speed_tau, L=DEFAULT_WHEELBASE, g=9.81,
               rear_slip_fix=False):
    """xdot = f(x, u, p, κ) — 실차 OCP 와 같은 9상태 식 (offline_ocp.build_ocp 의 f_expl)."""
    ops = ops_for(x, u, p, kappa)
    s, n, mu, vx, vy, r, fric, ws, delta = (x[i] for i in range(9))
    ws_ref, delta_ref = u[0], u[1]
    vx_dot, vy_dot, r_dot = body_dynamics(vx, vy, r, fric, ws, delta, p, mass, L, g, rear_slip_fix, ops)
    denom = 1.0 - n * kappa
    s_dot = (vx * ops.cos(mu) - vy * ops.sin(mu)) / denom
    n_dot = vx * ops.sin(mu) + vy * ops.cos(mu)
    mu_dot = r - kappa * s_dot
    return ops.stack(s_dot, n_dot, mu_dot, vx_dot, vy_dot, r_dot, 0.0 * fric,
                     (ws_ref - ws) / wheel_speed_tau, (delta_ref - delta) / steering_tau)


def cartesian_rhs(x, u, p, friction, mass, steering_tau, wheel_speed_tau, L=DEFAULT_WHEELBASE, g=9.81,
                  rear_slip_fix=False):
    """xdot — 전역 좌표 8상태 (트랙과 무관한 시뮬·E2E 용). 몸체 식은 frenet_rhs 와 같다."""
    ops = ops_for(x, u, p)
    X, Y, psi, vx, vy, r, ws, delta = (x[i] for i in range(8))
    vx_dot, vy_dot, r_dot = body_dynamics(vx, vy, r, friction, ws, delta, p, mass, L, g, rear_slip_fix, ops)
    return ops.stack(vx * ops.cos(psi) - vy * ops.sin(psi),
                     vx * ops.sin(psi) + vy * ops.cos(psi),
                     r, vx_dot, vy_dot, r_dot,
                     (u[0] - ws) / wheel_speed_tau, (u[1] - delta) / steering_tau)


def rk4(f, x, h, *args):
    k1 = f(x, *args)
    k2 = f(x + h / 2 * k1, *args)
    k3 = f(x + h / 2 * k2, *args)
    k4 = f(x + h * k3, *args)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


# ──────────────────────────────────────────────────────────────────────────
#  운동학 자전거 (mlcs_mpc/vehicle_model.py — 1단계 iLQR MPC 의 모델)
# ──────────────────────────────────────────────────────────────────────────
def kinematic_rhs(x, u, wheelbase=DEFAULT_WHEELBASE):
    """x = [X, Y, psi, v, delta] (뒤축 기준), u = [a, delta_dot]."""
    ops = ops_for(x, u)
    return ops.stack(x[3] * ops.cos(x[2]), x[3] * ops.sin(x[2]),
                     x[3] * ops.tan(x[4]) / wheelbase, u[0], u[1])
