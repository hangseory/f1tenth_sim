"""
원본과 같은 식인지 대조한다.

  1) 저자 casadi_car_model_naive.py (+ 실차 코드의 SafeSqrt, scale_for_mass) 와 dynamics.body_dynamics
  2) 실차 offline_ocp.build_ocp 의 9상태 f 와 dynamics.frenet_rhs

  두 저장소 경로를 환경변수로 준다 (없으면 건너뜀):
    HYPERMPC_CODE=/path/to/hypermpc_code   (github.com/hyper-mpc/hypermpc_code)
    MLCS_MPC=/path/to/mlcs_mpc
"""
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from yax_twin import load_car, dynamics as D  # noqa: E402

HC = os.environ.get('HYPERMPC_CODE')
MM = os.environ.get('MLCS_MPC')
cs = pytest.importorskip('casadi')


def random_states(rng, n=2000):
    vx = rng.uniform(0.25, 6.0, n)
    vy = rng.uniform(-0.6, 0.6, n)
    r = rng.uniform(-4, 4, n)
    ws = vx * (1 + rng.uniform(-0.3, 0.3, n))
    de = rng.uniform(-0.38, 0.38, n)
    fr = rng.uniform(0.3, 0.8, n)
    return vx, vy, r, fr, ws, de


def _stub_acados():
    """offline_ocp 를 acados 없이 import 하려고 acados_template 자리를 채운다 (식만 쓴다)."""
    class Any:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            v = Any()
            object.__setattr__(self, name, v)
            return v
    m = types.ModuleType('acados_template')
    m.AcadosOcp = m.AcadosOcpSolver = m.AcadosModel = Any
    sys.modules.setdefault('acados_template', m)


def _load_naive():
    """저자 저장소에서 그 파일 하나만 경로로 읽는다 (casadi·numpy 만 import 하는 파일)."""
    import importlib.util
    path = os.path.join(HC, 'robot_model', 'car', 'casadi_car_model_naive.py')
    spec = importlib.util.spec_from_file_location('author_naive', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _author_dyn():
    naive = _load_naive()

    class SafeSqrt:
        def __getattr__(self, k):
            return getattr(cs, k)

        @staticmethod
        def sqrt(x):
            return cs.sqrt(x + D.SLIP_EPS)
    naive.casadi = SafeSqrt()
    return naive.pacejca_single_track_casadi()


@pytest.mark.skipif(not HC, reason='HYPERMPC_CODE 없음')
def test_body_matches_author():
    dyn, _ = _author_dyn()
    car = load_car()
    p = car.p_dyn
    k = 5.1 / car.mass       # offline_ocp.scale_for_mass
    p_auth = np.r_[p[0] * k, p[1], p[2] * k, p[3] * k, p[4] * k, p[5:]]
    rng = np.random.default_rng(0)
    worst = 0.0
    for vx, vy, r, fr, ws, de in zip(*random_states(rng)):
        a = np.array(dyn([vx, vy, r, fr], [ws, de], p_auth)).ravel()[:3]
        b = np.array(D.body_dynamics(vx, vy, r, fr, ws, de, p, car.mass, L=0.33))
        worst = max(worst, float(np.max(np.abs(a - b) / (1 + np.abs(a)))))
    print('최대 상대오차', worst)
    assert worst < 1e-9


@pytest.mark.skipif(not (HC and MM), reason='HYPERMPC_CODE / MLCS_MPC 없음')
def test_frenet_matches_offline_ocp():
    _stub_acados()
    sys.path.insert(0, os.path.join(MM, 'hypermpc'))
    import offline_ocp as oo
    car = load_car()
    a = car.actuators['mpc']
    cfg = oo.make_cfg(steering_tau=a['steering_tau'], wheel_speed_tau=a['wheel_speed_tau'])
    oo.build_ocp(_author_dyn()[0], 2, 0.033, cfg)
    f = oo.build_ocp.last_f
    p = car.p_dyn
    rng = np.random.default_rng(1)
    worst = 0.0
    for vx, vy, r, fr, ws, de in zip(*random_states(rng, 500)):
        x = np.array([rng.uniform(0, 10), rng.uniform(-0.3, 0.3), rng.uniform(-0.5, 0.5),
                      vx, vy, r, fr, ws, de])
        u = np.array([rng.uniform(0, 5), rng.uniform(-0.4, 0.4)])
        kap = rng.uniform(-1.5, 1.5)
        ref = np.array(f(x, u, np.r_[p, kap])).ravel()
        mine = D.frenet_rhs(x, u, p, kap, car.mass, a['steering_tau'], a['wheel_speed_tau'], L=0.33)
        worst = max(worst, float(np.max(np.abs(ref - mine) / (1 + np.abs(ref)))))
    print('최대 상대오차', worst)
    assert worst < 1e-9


def test_numpy_casadi_same():
    """dynamics 의 numpy 경로와 casadi 경로가 같은 값."""
    car = load_car()
    a = car.actuators['mpc']
    x = cs.MX.sym('x', 9)
    u = cs.MX.sym('u', 2)
    p = cs.MX.sym('p', 30)
    k = cs.MX.sym('k')
    F = cs.Function('f', [x, u, p, k], [D.frenet_rhs(x, u, p, k, car.mass, a['steering_tau'],
                                                      a['wheel_speed_tau'])])
    rng = np.random.default_rng(2)
    for vx, vy, r, fr, ws, de in zip(*random_states(rng, 200)):
        xx = np.array([1.0, 0.1, 0.2, vx, vy, r, fr, ws, de])
        uu = np.array([2.0, 0.1])
        A = np.array(F(xx, uu, car.p_dyn, 0.7)).ravel()
        B = D.frenet_rhs(xx, uu, car.p_dyn, 0.7, car.mass, a['steering_tau'], a['wheel_speed_tau'])
        assert np.allclose(A, B, rtol=1e-10, atol=1e-10)
