"""Virtual car 1 with known answers, driven like the SysID procedure and recorded by the real logger."""
import math

import numpy as np
import yaml

from jetson.mlcs.data_logger import DataLogger
from jetson.session import CAR, new_log
from jetson import sysid  # noqa: F401  (yax_twin 경로)
from yax_twin.params import Car
from yax_twin.sim import Plant

TRUTH = dict(offset_x=-0.06, offset_y=0.02, yaw_offset=0.05, gain=4380., bias=0.012,
             delay=0.07, rate=3.0, tau=0.22, acc=5.0, dec=7.0, scale=4203/4380,
             map_cmd=[0, .2, .3, .4, .48], map_act=[0, .185, .272, .345, .372])


def true_car():
    raw = yaml.safe_load(CAR.read_text(encoding='utf8'))
    raw['vehicle_params'][0] = 0.080
    for key, scale in (('tire_front', (1, 1, 1.3, 1, .85, 1, 1, 1, .9, 1)),
                       ('tire_rear', (1, 1, 1.5, 1, 1.10, 1, .8, 1, .9, 1))):
        raw[key] = [a*b for a, b in zip(raw[key], scale)]
    raw['steering']['max_actual'] = 0.5
    raw['actuators']['measured'].update(
        steer_delay=TRUTH['delay'], steer_rate_limit=TRUTH['rate'], wheel_speed_tau=TRUTH['tau'],
        wheel_acc_max=TRUTH['acc'], wheel_dec_max=TRUTH['dec'], wheel_speed_scale=TRUTH['scale'])
    return Car(raw)


def procedure():
    """(tag, [(seconds, speed command, steering command)]) for every recording."""
    circles = [('circle', [(1, 0, 0)] + [(6, v, d*a) for v in (1.2, 1.5, 1.8)] + [(1, 0, 0)])
               for a in (.2, .3, .4, .48) for d in (1, -1)]
    limit = [('limit', [(1, 0, 0), (2, 1.6, d*a), (5, v, d*a), (1, 0, 0)])
             for a, v in ((.2, 2.4), (.3, 2.0), (.3, 2.3)) for d in (1, -1)]
    speed = [('speed', [(1, 0, .3*d)] + [(1.5, v, .3*d) for _ in range(5) for v in (1.8, 0)]) for d in (1, -1)]
    steer = [('steer', [(1, 0, 0), (1, v, 0)] + [(.8, v, s*a) for _ in range(4) for s in (1, -1)] + [(1, 0, 0)])
             for v in (1.4, 1.8) for a in (.3, .4)]
    rng = np.random.default_rng(3)

    def free(n):
        return [(1, 0, 0), (1, 1.4, 0)] + [(float(rng.uniform(.4, 1.2)), float(rng.uniform(1.3, 2.3)),
                                           float(rng.uniform(-.45, .45))) for _ in range(n)]
    return circles + limit + speed + steer + [('free', free(50)), ('valid', free(50))]


def record(site, vehicle, tag, plan, car, rng):
    plant = Plant(car, dt=0.01, substeps=4, frame='cartesian')
    lr, ox, oy, yo = plant.lr, TRUTH['offset_x'], TRUTH['offset_y'], TRUTH['yaw_offset']
    path = new_log(site, vehicle, tag=tag)
    with path.open('x', newline='', encoding='utf8') as f:
        log = DataLogger(f, site)
        t = 0.
        for seconds, u, steer in plan:
            act = math.copysign(np.interp(abs(steer), TRUTH['map_cmd'], TRUTH['map_act']), steer) + TRUTH['bias']
            for _ in range(int(seconds/.01)):
                k = round(t/.01)
                if k % 2 == 0:
                    log.receive('cmd', t, u, steer)
                    log.receive('vesc', t, plant.x[6]*TRUTH['gain'] + rng.normal(0, 15), None, 1., .1, 11.8)
                x, y, psi = plant.x[:3]
                c, s = math.cos(psi), math.sin(psi)
                # 무게중심 → 뒤축 → 마커 피벗 (보정 벡터의 반대)
                px = x - c*(lr + ox) + s*oy + rng.normal(0, 1e-4)
                py = y - s*(lr + ox) - c*oy + rng.normal(0, 1e-4)
                yaw = psi - yo + rng.normal(0, 5e-4)
                log.pose(t, t + .002, (px, py, .2, 0., 0., math.sin(yaw/2), math.cos(yaw/2)))
                plant.step([u, act])
                t += .01
    return path


def push(site, vehicle, rng):
    """Hand pushed at walking pace: no wheel slip, no command, no VESC."""
    path = new_log(site, vehicle, tag='push')
    with path.open('x', newline='', encoding='utf8') as f:
        log = DataLogger(f, site)
        t = x = y = psi = 0.
        for seconds, v, r in ((6, .35, 0), (12, .35, .35), (12, .35, -.35)):
            for _ in range(int(seconds/.01)):
                yaw = psi - TRUTH['yaw_offset'] + rng.normal(0, 5e-4)
                c, s = math.cos(psi), math.sin(psi)
                px = x - c*TRUTH['offset_x'] + s*TRUTH['offset_y'] + rng.normal(0, 1e-4)
                py = y - s*TRUTH['offset_x'] - c*TRUTH['offset_y'] + rng.normal(0, 1e-4)
                log.pose(t, t, (px, py, .2, 0., 0., math.sin(yaw/2), math.cos(yaw/2)))
                x, y, psi, t = x + .01*v*c, y + .01*v*s, psi + .01*r, t + .01
    return path


def record_all(site, vehicle, pick=lambda i, tag: True):
    car, rng = true_car(), np.random.default_rng(1)
    paths = [('push', push(site, vehicle, rng))] + [(tag, record(site, vehicle, tag, plan, car, rng)) for i, (tag, plan) in enumerate(procedure()) if pick(i, tag)]
    return ([p for tag, p in paths if tag != 'valid'], [p for tag, p in paths if tag == 'valid'], car)
