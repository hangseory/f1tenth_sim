"""합성 로그에서 행동 모방의 시간 정렬과 사후 분석의 경계를 확인한다."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from yax_twin.probes import action_batch, future_targets, history_indices  # noqa: E402


@pytest.fixture
def data():
    # 북쪽으로 주행한다. 실현 결과는 매 스텝 +1 m, 계획은 +2 m 및 왼쪽으로 1 m.
    row = np.arange(6)
    pose = np.column_stack([20 * (row // 3), row % 3, np.full(6, np.pi / 2)])
    plan = pose[:, None] + np.array([[0, 0, 0], [-1, 2, 0], [-2, 4, 0]])
    mpc_x = np.zeros((6, 3, 9))
    mpc_x[:, :, 3] = 10*row[:, None] + np.arange(3)
    x_next = np.zeros((6, 9))
    x_next[:, 3] = row + 1
    return dict(ep=row // 3, step=row % 3, done=row % 3 == 2, valid=np.ones(6, bool),
                pose=pose, pose_next=pose + [0, 1, 0], x_next=x_next,
                mpc_pose=plan, mpc_x=mpc_x, lidar=row[:, None], ws=row+10, r=row+20,
                u=np.stack([row, -row], axis=1), u_exec=np.stack([row+100, -row], axis=1))


def test_action_only(data):
    idx = history_indices(data, 2)
    np.testing.assert_array_equal(idx, [[0, 1], [1, 2], [3, 4], [4, 5]])
    idx_prev = history_indices(data, 2, previous_action=True)
    batch = action_batch(data, idx_prev, previous_action=True)
    assert set(batch) == {'lidar', 'motion', 'u', 'row'}
    np.testing.assert_array_equal(batch['row'], [2, 5])
    np.testing.assert_array_equal(batch['u'], [[2, -2], [5, -5]])
    np.testing.assert_array_equal(batch['motion'][0], [[11, 21, 100, 0], [12, 22, 101, -1]])
    np.testing.assert_array_equal(batch['lidar'][0], [[1], [2]])
    with pytest.raises(ValueError):
        action_batch(data, idx, previous_action=True)
    with pytest.raises(ValueError):
        action_batch(data, [[2, 3]])
    assert history_indices(data, 4).shape == (0, 4)


def test_current_plan_vs_realized(data):
    targets = future_targets(data, [1, 2])
    np.testing.assert_allclose(targets['plan_xy'][1], [[2, 1], [4, 2]])
    np.testing.assert_allclose(targets['actual_xy'][1], [[1, 0], [2, 0]], atol=1e-8)
    np.testing.assert_array_equal(targets['plan_vx'][1], [11, 12])
    np.testing.assert_array_equal(targets['actual_vx'][1], [2, 3])
    assert targets['plan_mask'].all()
    assert targets['mask'][:, 0].all()
    np.testing.assert_array_equal(targets['mask'][:, 1], [1, 1, 0, 1, 1, 0])
    assert np.isnan(targets['actual_xy'][[2, 5], 1]).all()
    assert np.isnan(targets['actual_vx'][[2, 5], 1]).all()


@pytest.mark.parametrize('key, row, value', [('step', 1, 7), ('valid', 1, False), ('done', 0, True)])
def test_no_crossing_gaps(data, key, row, value):
    data[key][row] = value
    np.testing.assert_array_equal(history_indices(data, 3), [[3, 4, 5]])
    t = future_targets(data, [2])
    assert t['plan_mask'][0, 0] and not t['mask'][0, 0]
    if key == 'valid':
        assert np.isnan(t['plan_xy'][1]).all()


@pytest.mark.parametrize('horizons', [[], [0], [3], [1.5]])
def test_horizon_range(data, horizons):
    with pytest.raises(ValueError):
        future_targets(data, horizons)
