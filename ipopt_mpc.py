"""
ipopt_mpc — formulation.py 를 CasADi + IPOPT 로 푸는 참조 MPC (acados 없이 어디서나 돈다).

  실시간용이 아니다 (N=60 에서 한 번에 수십~수백 ms). 쓰임새:
    · 정식화·파라미터가 맞는지 시뮬에서 확인
    · 모방학습 / E2E 용 전문가 데이터 (상태 → MPC 해) 만들기
    · RL 정책과 같은 트윈에서 비교할 기준선
  실차와 같은 SQP-RTI 결과는 acados_ocp.py 로.

    mpc = IpoptMPC(car, track, N=30)
    u, info = mpc.solve(x)        # x: Frenet 9상태 (Plant(frame='frenet').x)
"""
import casadi as cs
import numpy as np

from . import formulation as F


class IpoptMPC:
    def __init__(self, car, track, N=None, dt=None, p_dyn=None, ipopt_opts=None, **cfg_overrides):
        self.form = F.build(car, **cfg_overrides)
        cfg = self.form.cfg
        self.N = N or cfg['N']
        self.dt = dt or cfg['dt']
        cfg['N'], cfg['dt'] = self.N, self.dt
        self.track = track
        self.p_dyn = car.p_dyn if p_dyn is None else np.asarray(p_dyn)
        self.fn = self.form.functions()
        self._build(ipopt_opts or {})
        self.prev = None

    def _build(self, ipopt_opts):
        N, dt, cfg, form = self.N, self.dt, self.form.cfg, self.form
        f, l, lN, hf = self.fn['f'], self.fn['l'], self.fn['lN'], self.fn['h']
        opti = cs.Opti()
        X = opti.variable(F.NX, N + 1)
        U = opti.variable(F.NU, N)
        P = opti.parameter(form.np_total, N + 1)
        x0 = opti.parameter(F.NX)
        nh = form.nh
        Sl = opti.variable(nh, N) if nh else None
        z = cfg['track_slack']

        J = 0
        m = cfg['rk_steps']
        h = dt / m
        opti.subject_to(X[:, 0] == x0)
        for k in range(N):
            xk, uk, pk = X[:, k], U[:, k], P[:, k]
            J += l(xk, uk, pk)
            xn = xk
            for _ in range(m):
                k1 = f(xn, uk, pk)
                k2 = f(xn + h / 2 * k1, uk, pk)
                k3 = f(xn + h / 2 * k2, uk, pk)
                k4 = f(xn + h * k3, uk, pk)
                xn = xn + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            opti.subject_to(X[:, k + 1] == xn)
            opti.subject_to(opti.bounded(form.lbu, uk, form.ubu))
            if self.fn['g_ws'] is not None:
                gk = self.fn['g_ws'](xk, uk)
                if np.isfinite(form.lg_ws):
                    opti.subject_to(gk >= form.lg_ws)
                if np.isfinite(form.ug_ws):
                    opti.subject_to(gk <= form.ug_ws)
            if nh:
                # 스테이지 1..N 경계, 슬랙 L1 + 0.1·L2 (acados zl/Zl 와 같은 무게)
                sk = Sl[:, k]
                opti.subject_to(hf(X[:, k + 1], P[:, k + 1]) + sk >= 0)
                opti.subject_to(sk >= 0)
                J += z * cs.sum1(sk) + 0.5 * 0.1 * z * cs.sumsqr(sk)
        J += lN(X[:, N], P[:, N])
        opti.minimize(J)
        opts = {'expand': True, 'ipopt.print_level': 0, 'print_time': 0, 'ipopt.max_iter': 200,
                'ipopt.tol': 1e-6, 'ipopt.sb': 'yes'}
        opts.update(ipopt_opts)
        opti.solver('ipopt', opts)
        self.opti, self.X, self.U, self.P, self.x0, self.Sl = opti, X, U, P, x0, Sl

    def solve(self, x):
        cfg = self.form.cfg
        x = np.array(x, float)
        x[3] = max(x[3], cfg['v_floor'])        # 실차 make_state 와 같다
        x[7] = max(x[7], cfg['v_floor'])
        s_off = x[0]
        xr = x.copy()
        xr[0] = 0.0                              # −s 비용은 이동 불변 — 수치 안정을 위해 0 에서
        if self.prev is not None:
            Xg, Ug = self.prev
            Xg = np.hstack([Xg[:, 1:], Xg[:, -1:]])
            Ug = np.hstack([Ug[:, 1:], Ug[:, -1:]])
            Xg[0] -= Xg[0, 0] - 0.0
            Xg[:, 0] = xr
        else:
            Xg = np.tile(xr[:, None], (1, self.N + 1))
            Xg[0] = xr[3] * self.dt * np.arange(self.N + 1)
            Ug = np.tile(np.array([[xr[7]], [xr[8]]]), (1, self.N))
        s_pred = s_off + Xg[0]
        Pm = F.stage_params(self.form, self.track, x, s_pred, self.p_dyn, self.N).T
        o = self.opti
        o.set_value(self.x0, xr)
        o.set_value(self.P, Pm)
        o.set_initial(self.X, Xg)
        o.set_initial(self.U, Ug)
        try:
            sol = o.solve()
            ok = True
        except RuntimeError:
            sol = o.debug
            ok = False
        Xs, Us = np.array(sol.value(self.X)), np.array(sol.value(self.U))
        if ok:
            self.prev = (Xs, Us)
        else:
            self.prev = None
        info = dict(ok=ok, X=Xs + np.r_[s_off, np.zeros(F.NX - 1)][:, None], U=Us,
                    stats=o.stats().get('return_status'))
        return Us[:, 0], info

    def reset(self):
        self.prev = None
