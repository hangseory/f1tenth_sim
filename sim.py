"""
sim — 디지털 트윈 '차' (plant). 명령을 받아 dt 만큼 적분한다.

    from yax_twin import load_car, Plant, Track
    car = load_car()
    plant = Plant(car, frame='frenet', track=Track.load('o_track'))
    x = plant.reset(s=0.0, vx=1.0)
    x = plant.step([1.5, 0.1])          # u = [바퀴 선속도 명령 m/s, 실제 조향각 명령 rad]

■ 실차 코드 make_plant (offline_ocp.py) 와 같은 것 / 다른 것

  같다  · 몸체 동역학·Frenet 식 (dynamics.frenet_rhs), RK4, 구간당 16 하위 스텝
        · actuator='mpc' 면 OCP 가 믿는 1차 지연 (τ_δ 0.13, τ_ws 0.40) 그대로 → 모델 오차 0 인 차
  더함  · actuator='measured' (기본): 11-26 실측 서보 = 순수 지연 0.05 s + 각속도 상한 2.2 rad/s,
          바퀴 = VESC 11-30 땅 위 1차 τ 0.15 + 가감속 ±8 m/s² + 속도 비율 1.04 (명령보다 4 % 빠름).
          MPC 모델과 일부러 다르다 (= 실차 갭).
        · 저속 섞기: vx < v_blend[1] 에서 운동학 모델과 섞는다. 저자 슬립 식은 vx → 0 에서
          강성이 ~200/vx 1/s 로 커져 정지·출발을 적분할 수 없다 (실차 MPC 는 v_floor 0.25 로 피한다).
          ★ 이 구간은 동정한 값이 아니다 — 출발/정지를 '돌아가게' 하는 장치다. 연구 결과를
            저속 거동에 기대지 말 것.
        · frame='cartesian': 전역 (X, Y, ψ) 8상태. 트랙 없이 돌리거나 센서 시뮬을 붙일 때.
"""
import numpy as np

from . import dynamics as D


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Plant:
    def __init__(self, car, dt=None, substeps=16, actuator='measured', frame='frenet', track=None,
                 v_blend=(0.3, 0.6), friction=None, steer_gain=1.0):
        assert frame in ('frenet', 'cartesian')
        assert actuator in ('measured', 'mpc')
        if frame == 'frenet':
            assert track is not None, 'frame=frenet 은 track 이 필요하다'
        self.car = car
        self.dt = float(dt if dt is not None else car.ocp['dt'])
        self.h = self.dt / substeps
        self.substeps = substeps
        self.frame = frame
        self.track = track
        self.v_blend = v_blend
        self.friction = car.friction if friction is None else friction
        self.steer_gain = steer_gain      # 차가 같은 조향에 gain 배 더 돈다 (대회장 바닥 ×1.1 재현용)
        self.p = car.p_dyn.copy()
        self.m, self.L, self.g = car.mass, car.L, car.g
        self.lr = self.p[1]
        self.fix = car.rear_slip_fix
        self.max_delta = car.steering['max_actual']

        a = car.actuators['mpc'] if actuator == 'mpc' else car.actuators['measured']
        self.ws_scale = 1.0
        if actuator == 'mpc':
            self.steer_delay, self.steer_rate = 0.0, np.inf
            self.steer_tau = a['steering_tau']
            self.ws_tau, self.ws_delay = a['wheel_speed_tau'], 0.0
            self.ws_acc, self.ws_dec = a.get('ws_acc_max', 0.0), a.get('ws_dec_max', 0.0)
        else:
            self.ws_scale = a.get('wheel_speed_scale', 1.0)
            self.steer_delay = a['steer_delay']
            self.steer_rate = a['steer_rate_limit'] or np.inf
            self.steer_tau = max(a.get('steer_tau', 0.0), 0.005)    # 0 이면 사실상 즉시 (5 ms)
            self.ws_tau, self.ws_delay = a['wheel_speed_tau'], a.get('wheel_delay', 0.0)
            self.ws_acc, self.ws_dec = a.get('wheel_acc_max', 0.0), a.get('wheel_dec_max', 0.0)
        self.actuator = actuator
        self.reset()

    # ── 상태 ────────────────────────────────────────────────────────────
    def reset(self, x0=None, **kw):
        """x0 를 주거나 이름으로 (s, n, mu / X, Y, psi, vx, vy, r, ws, delta). 나머지 0, ws 는 vx."""
        if x0 is None:
            names = (['s', 'n', 'mu', 'vx', 'vy', 'r', 'friction', 'ws', 'delta'] if self.frame == 'frenet'
                     else ['X', 'Y', 'psi', 'vx', 'vy', 'r', 'ws', 'delta'])
            x0 = np.zeros(len(names))
            kw.setdefault('ws', kw.get('vx', 0.0))
            if self.frame == 'frenet':
                kw.setdefault('friction', self.friction)
            for k, v in kw.items():
                x0[names.index(k)] = v
        self.x = np.array(x0, dtype=float)
        self.t = 0.0
        u0 = np.array([self.x[self._iws], self.x[self._idelta]])
        self._queue = [(-1e9, u0)]
        if self.track is not None and self.frame == 'frenet':
            self.track.reset()
        return self.x.copy()

    @property
    def _iws(self):
        return 7 if self.frame == 'frenet' else 6

    @property
    def _idelta(self):
        return 8 if self.frame == 'frenet' else 7

    def body(self):
        """(vx, vy, r, ws, delta)"""
        i = 3
        return self.x[i], self.x[i + 1], self.x[i + 2], self.x[self._iws], self.x[self._idelta]

    # ── 적분 ────────────────────────────────────────────────────────────
    def _cmd_at(self, t):
        """지연을 거친 (ws_cmd, delta_cmd)."""
        u = np.empty(2)
        for j, d in ((0, self.ws_delay), (1, self.steer_delay)):
            val = self._queue[0][1][j]
            for ti, ui in self._queue:
                if ti + d <= t + 1e-12:
                    val = ui[j]
            u[j] = val
        return u

    def _rhs(self, x, u):
        fr = self.frame == 'frenet'
        o = 3
        vx, vy, r = x[o], x[o + 1], x[o + 2]
        fric = x[6] if fr else self.friction
        ws, delta = x[self._iws], x[self._idelta]
        delta_eff = delta * self.steer_gain

        # 몸체: 동역학 ↔ 운동학 섞기
        lo, hi = self.v_blend
        w = float(np.clip((vx - lo) / (hi - lo), 0.0, 1.0)) if hi > lo else 1.0
        dyn = kin = 0.0
        if w > 0.0:
            dyn = np.array(D.body_dynamics(vx, vy, r, fric, ws, delta_eff, self.p, self.m, self.L,
                                           self.g, self.fix, D.NP))
        if w < 1.0:
            r_t = vx * np.tan(delta_eff) / self.L
            vy_t = self.lr * r_t
            drag = (self.p[2] * np.sign(vx) + self.p[4] * vx + self.p[3] * vx * abs(vx)) / self.m
            kin = np.array([(ws - vx) / 0.05 - drag, (vy_t - vy) / 0.02, (r_t - r) / 0.02])
        vxd, vyd, rd = w * dyn + (1.0 - w) * kin

        # 액추에이터
        ws_d = (u[0] * self.ws_scale - ws) / self.ws_tau
        if self.ws_acc > 0:
            ws_d = min(ws_d, self.ws_acc)
        if self.ws_dec > 0:
            ws_d = max(ws_d, -self.ws_dec)
        de_d = float(np.clip((u[1] - delta) / self.steer_tau, -self.steer_rate, self.steer_rate))

        if fr:
            s, n, mu = x[0], x[1], x[2]
            k = float(self.track.kappa_at(s))
            sd = (vx * np.cos(mu) - vy * np.sin(mu)) / (1.0 - n * k)
            return np.array([sd, vx * np.sin(mu) + vy * np.cos(mu), r - k * sd,
                             vxd, vyd, rd, 0.0, ws_d, de_d])
        psi = x[2]
        return np.array([vx * np.cos(psi) - vy * np.sin(psi), vx * np.sin(psi) + vy * np.cos(psi), r,
                         vxd, vyd, rd, ws_d, de_d])

    def step(self, u_cmd):
        """u_cmd = [ws_ref, delta_ref] 를 지금 내고 dt 만큼 진행. → 새 상태."""
        u_cmd = np.asarray(u_cmd, dtype=float).copy()
        u_cmd[1] = np.clip(u_cmd[1], -self.max_delta, self.max_delta)
        self._queue.append((self.t, u_cmd))
        keep = max(self.steer_delay, self.ws_delay) + self.dt
        while len(self._queue) > 2 and self._queue[1][0] + keep < self.t:
            self._queue.pop(0)
        x, h = self.x, self.h
        for i in range(self.substeps):
            t = self.t + i * h
            u = self._cmd_at(t)      # 하위 스텝 안에서는 명령 고정 (ZOH)
            k1 = self._rhs(x, u)
            k2 = self._rhs(x + h / 2 * k1, u)
            k3 = self._rhs(x + h / 2 * k2, u)
            k4 = self._rhs(x + h * k3, u)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if self.frame == 'frenet':
            x[2] = _wrap(x[2])
        else:
            x[2] = _wrap(x[2])
        self.x = x
        self.t += self.dt
        return x.copy()

    # ── 좌표 ────────────────────────────────────────────────────────────
    def pose(self):
        """무게중심 전역 (X, Y, ψ). Frenet 이면 트랙으로 환산."""
        if self.frame == 'cartesian':
            return float(self.x[0]), float(self.x[1]), float(self.x[2])
        X, Y = self.track.xy(self.x[0], self.x[1])
        return float(X), float(Y), float(_wrap(self.track.heading_at(self.x[0]) + self.x[2]))

    def tire(self):
        """지금 슬립각·슬립률·타이어 힘 (dict)."""
        vx, vy, r, ws, delta = self.body()
        fric = self.x[6] if self.frame == 'frenet' else self.friction
        return D.tire_quantities(max(vx, 1e-3), vy, r, fric, ws, delta, self.p, self.m, self.L,
                                 self.g, self.fix, D.NP)
