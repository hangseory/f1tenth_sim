"""트윈 자체 시험 — 원본 저장소 없이 돈다.  python3 -m pytest -q tests"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from yax_twin import load_car, Plant, Track, available_tracks, dynamics as D  # noqa: E402


def test_car_selection(monkeypatch):
    monkeypatch.delenv('YAX_CAR', raising=False)
    car1 = load_car('car1')
    baseline = load_car('car')
    assert load_car().raw == car1.raw
    monkeypatch.setenv('YAX_CAR', 'car')
    assert load_car().raw == baseline.raw
    assert load_car('car1').raw == car1.raw


def test_params_loaded():
    car = load_car()
    assert car.p_dyn.shape == (30,)
    assert car.mass == 2.750 and car.L == 0.320
    g = car.raw['geometry']
    assert car.param('lr') == g['lr'] == 0.15616
    assert g['lf'] + g['lr'] == pytest.approx(car.L)
    assert g['front_overhang'] + car.L + g['rear_overhang'] == pytest.approx(g['vehicle_length'])
    c2 = car.with_overrides(friction=0.5, I_z=0.2, **{'ocp.q_delta': 2.0})
    assert c2.friction == 0.5 and c2.param('I_z') == 0.2 and c2.ocp['q_delta'] == 2.0
    assert car.friction == 0.41          # 원본은 그대로


def test_tracks():
    names = available_tracks()
    assert 'o_track' in names
    for n in names:
        t = Track.load(n)
        assert t.length > 5 and np.all(t.w_left > 0) and np.all(t.w_right > 0)


def test_zero_slip_no_nan():
    """슬립 정확히 0 인 직진 — 실차 코드가 막은 0/0."""
    car = load_car()
    out = D.body_dynamics(1.0, 0.0, 0.0, 0.41, 1.0, 0.0, car.p_dyn, car.mass)
    assert np.all(np.isfinite(out))


def test_steady_circle_close_to_kinematic():
    """저속 원선회는 운동학 반경에 가깝다 (L / tan δ)."""
    car = load_car()
    pl = Plant(car, frame='cartesian')
    x = pl.reset(vx=1.0)
    for _ in range(150):
        x = pl.step([1.0, 0.2])
    R = x[3] / x[5]
    assert abs(R - car.L / np.tan(0.2)) / R < 0.15


@pytest.mark.parametrize('actuator', ['mpc', 'measured'])
def test_lap_from_rest(actuator):
    # Preserve the original 330 mm YAX feedback regression with its original geometry.
    car = load_car('car')
    car = car.with_overrides(mass=3.284, lr=0.1537, **{'geometry.wheelbase': 0.33,
                             'geometry.lf': 0.1763, 'geometry.lr': 0.1537})
    tr = Track.load('o_track')
    pl = Plant(car, frame='frenet', track=tr, actuator=actuator)
    x = pl.reset(s=0.0, vx=0.0)
    for _ in range(260):
        k = float(tr.kappa_at(x[0] + 0.3))
        x = pl.step([2.0, np.arctan(car.L * k) - 1.2 * x[1] - 0.9 * x[2]])
        assert np.all(np.isfinite(x))
        assert abs(x[1]) < 0.15
    assert x[0] > tr.length


@pytest.mark.parametrize('actuator', ['mpc', 'measured'])
@pytest.mark.parametrize('model, speed', [('car', 2.0), ('car1', 1.6)])
def test_our_car_clearance(actuator, model, speed):
    from yax_twin.env import YaxRaceEnv
    env = YaxRaceEnv(car=load_car(model), start='fixed', actuator=actuator, obs='lidar')
    env.reset(options={'s': 0.0, 'vx': 0.0})
    assert env.crash_margin == 0.14
    assert env.lidar.mount_x == pytest.approx(0.11384)
    pl, tr = env.plant, env.track
    x = pl.x
    # This simple feedback law runs wide at 2 m/s with car1's fitted tyres.
    # Keep the baseline run at 2 m/s and the same clearance for both cars.
    for _ in range(260):
        k = tr.kappa_at(x[0] + pl.L)
        x = pl.step([speed, np.arctan(pl.L * k) - x[1] - x[2]])
        lo, hi = tr.bounds_at(x[0], env.crash_margin)
        assert np.all(np.isfinite(x)) and lo < x[1] < hi
    assert x[0] > tr.length


def test_lidar_straight():
    from yax_twin.lidar import Lidar
    tr = Track.load('o_track')
    lid = Lidar(tr, noise_std=0.0, mount_x=0.0)
    s = float(tr.s[np.argmin(np.abs(tr.kappa))])
    X, Y = tr.xy(s, 0.0)
    psi = float(tr.heading_at(s))
    r = lid.scan(float(X), float(Y), psi)
    a = np.rad2deg(lid.angles)
    lo, hi = tr.bounds_at(s, 0.0)
    assert abs(r[np.argmin(abs(a - 90))] - hi) < 0.02
    assert abs(r[np.argmin(abs(a + 90))] + lo) < 0.02


def test_env():
    gym = pytest.importorskip('gymnasium')
    from gymnasium.utils.env_checker import check_env
    from yax_twin.env import YaxRaceEnv
    for obs in ('state', 'lidar'):
        env = YaxRaceEnv(obs=obs, seed=0, domain_rand=True)
        check_env(env, skip_render_check=True)


def test_ipopt_mpc_few_steps():
    pytest.importorskip('casadi')
    from yax_twin.mpc.ipopt_mpc import IpoptMPC
    car = load_car()
    tr = Track.load('o_track')
    mpc = IpoptMPC(car, tr, N=20, v_max=1.5, wall_margin=0.16)
    pl = Plant(car, frame='frenet', track=tr)
    x = pl.reset(s=0.0, vx=0.5)
    for _ in range(5):
        u, info = mpc.solve(x)
        assert info['ok']
        x = pl.step(u)
    assert x[0] > 0.05
