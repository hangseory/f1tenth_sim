"""
params — config/car.yaml 을 읽어 차량 파라미터 객체로.

    from yax_twin import load_car
    car = load_car()                 # 패키지 기본 car.yaml
    car.p_dyn                        # (30,) 동역학 파라미터 벡터 (dynamics.py 순서)
    car.with_overrides(friction=0.6) # 도메인 랜덤화 등에 쓰는 복사본
"""
import copy
import os
from dataclasses import dataclass, field

import numpy as np
import yaml

DEFAULT_YAML = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config', 'car.yaml')

# p[0:30] 이름 — 저자 casadi_car_model_naive.py 와 같은 순서
VEHICLE_KEYS = ['I_z', 'lr', 'Cd0', 'Cd2', 'Cd1', 'I_e', 'K_fi', 'b1', 'b0', 'R']
TIRE_KEYS = ['Sx_p', 'Alpha_p', 'By', 'Cy', 'Dy', 'Ey', 'Bx', 'Cx', 'Dx', 'Ex']
PARAM_NAMES = (VEHICLE_KEYS
               + [k + '_f' for k in TIRE_KEYS]
               + [k + '_r' for k in TIRE_KEYS])
N_DYN = 30


@dataclass
class Car:
    raw: dict = field(repr=False)

    # 편의 속성 ------------------------------------------------------------
    @property
    def L(self):
        return float(self.raw['geometry']['wheelbase'])

    @property
    def mass(self):
        return float(self.raw['mass'])

    @property
    def g(self):
        return float(self.raw.get('g', 9.81))

    @property
    def friction(self):
        return float(self.raw['friction'])

    @property
    def rear_slip_fix(self):
        return bool(self.raw.get('rear_slip_fix', False))

    @property
    def p_dyn(self):
        r = self.raw
        p = np.array(r['vehicle_params'] + r['tire_front'] + r['tire_rear'], dtype=float)
        assert p.size == N_DYN
        return p

    @property
    def steering(self):
        return self.raw['steering']

    @property
    def actuators(self):
        return self.raw['actuators']

    @property
    def ocp(self):
        return self.raw['ocp']

    # ---------------------------------------------------------------------
    def param(self, name):
        """p_dyn 의 한 값을 이름으로 ('I_z', 'Dy_r' ...)."""
        return float(self.p_dyn[PARAM_NAMES.index(name)])

    def with_overrides(self, **kw):
        """복사본. 키는 최상위 키 (mass, friction ...) 또는 p_dyn 이름 (I_z, Dy_f ...)
        또는 'section.key' (ocp.q_delta, actuators.measured.steer_delay ...)."""
        raw = copy.deepcopy(self.raw)
        for k, v in kw.items():
            if k in PARAM_NAMES:
                i = PARAM_NAMES.index(k)
                sec, j = (('vehicle_params', i) if i < 10 else
                          ('tire_front', i - 10) if i < 20 else ('tire_rear', i - 20))
                raw[sec][j] = float(v)
            elif '.' in k:
                d = raw
                *path, last = k.split('.')
                for p in path:
                    d = d[p]
                d[last] = v
            else:
                raw[k] = v
        return Car(raw)

    def steer_cmd_to_actual(self, cmd):
        s = self.steering
        return np.sign(cmd) * np.interp(np.abs(cmd), s['map_cmd'], s['map_act'])

    def steer_actual_to_cmd(self, act):
        s = self.steering
        return np.sign(act) * np.interp(np.abs(act), s['map_act'], s['map_cmd'])


def load_car(path=None):
    """path: yaml 경로 또는 config/ 안의 이름('car1'). 생략하면 환경변수 YAX_CAR, 그것도 없으면 car.yaml."""
    path = path or os.environ.get('YAX_CAR') or DEFAULT_YAML
    if not os.path.splitext(path)[1]:
        path = os.path.join(os.path.dirname(DEFAULT_YAML), path + '.yaml')
    with open(path, encoding='utf8') as f:
        return Car(yaml.safe_load(f))
