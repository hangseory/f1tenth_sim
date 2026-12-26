"""
env — Gymnasium 환경 (teacher RL 용 + E2E 학생 관측).

    import gymnasium as gym
    from yax_twin.env import YaxRaceEnv
    env = YaxRaceEnv(track='o_track', obs='state')        # teacher: 특권 상태 관측
    env = YaxRaceEnv(track='o_track', obs='lidar')        # student: 라이다 + 속도 (실차에서 얻을 수 있는 것만)

■ 행동  a ∈ [-1, 1]²  →  ws_ref = (a0+1)/2 · v_max,   delta_ref = a1 · max_steer (실제 조향 0.378 rad)
        실차 MPC 출력과 같은 단위 (바퀴 선속도 명령, 실제 조향각). 서보 명령은 car.steer_actual_to_cmd.

■ 관측
  state : [vx, vy, r, ws, delta, n, mu, 왼벽까지, 오른벽까지, κ(s + 0.25·1..K)]   — 무게중심, Frenet
  lidar : [라이다 (n_beams, 0~range_max), ws, r, delta]                         — 실차 센서로 얻는 값
          (ws = VESC 바퀴 속도, r = IMU 자이로, delta = 조향 상태)
  both  : dict(state=..., lidar=...)

■ 보상 (기본)  Δs (진행 m)  − c_n·n²·dt  − c_du·|Δa|²  − 충돌 crash_penalty
  MPC 비용의 '−s + 정규항' 을 RL 식으로 옮긴 것. 정규항 가중은 reward_cfg 로 바꾼다.

■ 종료  생성 맵은 차체 직사각형과 벽·장애물 접촉, 기존 트랙은 n이 벽 − crash_margin 밖이면 충돌.
        역주행 (|mu| > 1.6), 시간 초과도 종료 조건이다.

■ 도메인 랜덤화 (domain_rand=True)  마찰·질량·I_z·타이어 D·서보 지연·조향 배율을 매 reset 마다 흔든다.
  실차 동정값에 기대는 정도를 줄이고 sim2real 을 견디게 하는 용도. 범위는 RAND_DEFAULT.
"""
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except ImportError:          # gymnasium 없이도 import 는 되게
    gym = spaces = None
    _Base = object

from .collision import BodyCollision
from .lidar import Lidar
from .params import load_car
from .sim import Plant
from .track import Track

RAND_DEFAULT = {
    'friction': (0.85, 1.15),              # 배율
    'mass': (0.95, 1.05),
    'I_z': (0.8, 1.2),
    'Dy_f': (0.85, 1.15), 'Dy_r': (0.85, 1.15),
    'actuators.measured.steer_delay': (0.03, 0.07),     # 절대값 s
    'steer_gain': (0.95, 1.10),                         # 대회장 바닥 ×1.1 관찰
}


class YaxRaceEnv(_Base):
    metadata = {'render_modes': []}

    def __init__(self, track='o_track', obs='state', car=None, v_max=2.0, dt=None, max_time=30.0,
                 actuator='measured', n_kappa=10, lidar_beams=1081, lidar_noise=0.03,
                 domain_rand=False, rand_ranges=None, start='random', reward_cfg=None, seed=None,
                 crash_margin=None):
        self.base_car = car or load_car()
        self.track = Track.load(track) if isinstance(track, str) else track
        self.obs_mode = obs
        self.v_max = v_max
        self.dt = dt or self.base_car.ocp['dt']
        self.max_steps = int(max_time / self.dt)
        self.actuator = actuator
        self.n_kappa = n_kappa
        self.domain_rand = domain_rand
        self.rand_ranges = rand_ranges or RAND_DEFAULT
        self.start = start
        self.crash_margin = (self.base_car.raw['geometry']['vehicle_width'] / 2
                             if crash_margin is None else crash_margin)
        self.body_collision = (BodyCollision(self.track, self.base_car, self.crash_margin)
                               if getattr(self.track, 'map_info', None) is not None else None)
        self.rc = dict(c_n=0.0, c_du=0.05, crash_penalty=10.0)
        self.rc.update(reward_cfg or {})
        self.rng = np.random.default_rng(seed)
        self.lidar = Lidar(self.track, n_beams=lidar_beams, noise_std=lidar_noise,
                           car=self.base_car, rng=self.rng) if obs in ('lidar', 'both') else None
        self.max_steer = self.base_car.steering['max_actual']
        self._make_plant(self.base_car, 1.0)

        if spaces is not None:
            self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
            ns = 9 + n_kappa
            nl = lidar_beams + 3
            box = lambda n: spaces.Box(-np.inf, np.inf, (n,), np.float32)  # noqa: E731
            self.observation_space = (box(ns) if obs == 'state' else box(nl) if obs == 'lidar'
                                      else spaces.Dict(state=box(ns), lidar=box(nl)))

    # ──────────────────────────────────────────────────────────────────
    def _make_plant(self, car, steer_gain):
        self.car = car
        self.plant = Plant(car, dt=self.dt, frame='frenet', track=self.track,
                           actuator=self.actuator, steer_gain=steer_gain)

    def _randomize(self):
        kw, gain = {}, 1.0
        for k, (lo, hi) in self.rand_ranges.items():
            v = self.rng.uniform(lo, hi)
            if k == 'steer_gain':
                gain = v
            elif k.startswith('actuators.'):
                kw[k] = v
            elif k in ('friction', 'mass'):
                kw[k] = getattr(self.base_car, k) * v
            else:
                kw[k] = self.base_car.param(k) * v
        self._make_plant(self.base_car.with_overrides(**kw), gain)
        self.rand_sample = dict(kw, steer_gain=gain)

    def reset(self, seed=None, options=None):
        if gym is not None:
            super().reset(seed=seed)
            if seed is not None or not hasattr(self, '_seeded'):
                self.rng = self.np_random
                self._seeded = True
        elif seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.lidar is not None:
            self.lidar.rng = self.rng
        if self.domain_rand:
            self._randomize()
        else:
            self._make_plant(self.base_car, 1.0)
        options = options or {}
        s0 = 0.0
        if self.start == 'random':
            s0 = (self.rng.choice(self.track.start_s) if self.body_collision is not None
                  else self.rng.uniform(0, self.track.length))
        s0 = options.get('s', s0)
        v0 = options.get('vx', self.rng.uniform(0.3, 1.0) if self.start == 'random' else 0.5)
        self.plant.reset(s=s0, vx=v0, n=options.get('n', 0.0), mu=options.get('mu', 0.0))
        self.steps = 0
        self.prev_a = np.zeros(2)
        self.s_start = s0
        return self._obs(), {}

    def action_to_u(self, a):
        a = np.clip(np.asarray(a, float), -1, 1)
        return np.array([(a[0] + 1) / 2 * self.v_max, a[1] * self.max_steer])

    def u_to_action(self, u):
        return np.array([2 * u[0] / self.v_max - 1, u[1] / self.max_steer])

    def step(self, a):
        a = np.clip(np.asarray(a, float), -1, 1)
        s_before = self.plant.x[0]
        x = self.plant.step(self.action_to_u(a))
        self.steps += 1
        ds = x[0] - s_before
        crashed = bool(abs(x[2]) > 1.6 or not np.all(np.isfinite(x)))
        if not crashed:
            if self.body_collision is not None:
                crashed = self.body_collision.intersects(self.plant.pose())
            else:
                lo, hi = self.track.bounds_at(x[0], self.crash_margin)
                crashed = bool(x[1] < lo or x[1] > hi)
        r = ds - self.rc['c_n'] * x[1] ** 2 * self.dt - self.rc['c_du'] * float(np.sum((a - self.prev_a) ** 2))
        if crashed:
            r -= self.rc['crash_penalty']
        self.prev_a = a
        trunc = self.steps >= self.max_steps
        info = dict(s=x[0] - self.s_start, lap_progress=(x[0] - self.s_start) / self.track.length,
                    crashed=crashed, u=self.action_to_u(a))
        return self._obs(), float(r), crashed, trunc, info

    # ──────────────────────────────────────────────────────────────────
    def state_obs(self):
        x = self.plant.x
        lo, hi = self.track.bounds_at(x[0], 0.0)
        kap = self.track.lookahead_kappa(x[0], 0.25 * np.arange(1, self.n_kappa + 1))
        return np.r_[x[3], x[4], x[5], x[7], x[8], x[1], x[2], hi - x[1], x[1] - lo, kap].astype(np.float32)

    def lidar_obs(self):
        x = self.plant.x
        return np.r_[self.lidar.scan(*self.plant.pose()), x[7], x[5], x[8]].astype(np.float32)

    def _obs(self):
        if self.obs_mode == 'state':
            return self.state_obs()
        if self.obs_mode == 'lidar':
            return self.lidar_obs()
        return dict(state=self.state_obs(), lidar=self.lidar_obs())


if gym is not None:
    try:
        gym.register(id='YaxRace-v0', entry_point='yax_twin.env:YaxRaceEnv')
    except Exception:
        pass
