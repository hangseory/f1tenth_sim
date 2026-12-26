"""센서 가시성과 전역 지도 정답, 닫힌 트랙 경계, 관측 시점을 검증한다."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yax_twin import Track  # noqa: E402
from yax_twin.lidar import Lidar  # noqa: E402
from yax_twin.map_labels import MapLabeler, metadata  # noqa: E402


@pytest.fixture
def track():
    return Track.load('o_track')


@pytest.fixture
def scan():
    return SimpleNamespace(angles=np.linspace(-1., 1., 5),
                           last_hit=np.array([2, 2, 1, 1, 0], np.int16),
                           last_ranges=np.array([.3, .5, 2., .7, np.inf]))


def test_current_and_wrapped_lookahead(track, scan):
    t = track
    t.bumps[0] = [.03, .01]
    t.w_left = t.w_left.copy() - t.bumps[:, 0]
    t.w_right = t.w_right.copy() - t.bumps[:, 1]
    meta = metadata(t)
    labeler = MapLabeler(t)
    yaw = t.heading[0] + .23 + 2 * np.pi
    x = np.zeros(9)
    row = labeler.at(x, [t.x[0], t.y[0], yaw], scan)
    g = row['cnn_geometry']
    assert g.shape == (len(meta['cnn_lookahead_m']), len(meta['cnn_geometry_names']))
    np.testing.assert_allclose(g[0, :5], [t.kappa[0], -.23, t.w_left[0], t.w_right[0],
                                          t.w_left[0] + t.w_right[0]])
    np.testing.assert_allclose(g[0, 7:], [.03, .01, -.01])
    assert row['cnn_forward_m'] == 2.
    assert row['cnn_obstacle_id'] == -1 and not row['cnn_obstacle_visible']
    assert np.isnan(row['cnn_obstacle_range_m']) and np.isnan(row['cnn_obstacle_xy']).all()
    x[0] = t.length - .5
    wrapped = labeler.at(x, [0., 0., yaw], scan)
    np.testing.assert_allclose(wrapped['cnn_geometry'][2], g[0], atol=1e-7)


def test_signed_wall_slope(scan):
    s, zero = np.arange(5.), np.zeros(5)
    w = np.array([.6, .5, .5, .5, .5])
    t = Track.from_arrays(s, s, zero, zero, zero, w, w)
    g = MapLabeler(t).at(np.zeros(9), [0., 0., 0.], scan)['cnn_geometry']
    np.testing.assert_allclose(g[0, 5:7], np.arctan([-.1, .1]))
    np.testing.assert_allclose(g[-1, 5:7], 0.)


def test_nearest_visible_obstacle_and_scan_snapshot(track, scan):
    # 0번은 가려져 있다. 2번이 1번보다 가까운 표면에서 탐지된다.
    square = np.array([[-1., -1.], [-1., 1.], [1., 1.], [1., -1.]]) * .1
    track.obstacles = [square + [3., 1.3], square + [4., 3.], square + [2., 3.]]
    labeler = MapLabeler(track)
    scan.last_hit[:] = [4, 2, 0, 5, 1]
    scan.last_ranges[:] = [2.3, .5, np.inf, 2.1, .7]
    row = labeler.at(np.zeros(9), [3., 1., np.pi / 2], scan)
    scan.last_hit[:] = 0
    assert np.isnan(row['cnn_forward_m'])
    assert row['cnn_obstacle_visible'] and row['cnn_obstacle_id'] == 2
    assert row['cnn_obstacle_range_m'] == pytest.approx(2.1)
    np.testing.assert_allclose(row['cnn_obstacle_xy'], [2., 1.])
    assert metadata(track)['cnn_hit_codes'][row['cnn_hit'][3]] == 'obstacle_2'


def test_sensor_targets_use_physical_obstacle_before_noise(track):
    pose = np.array([track.x[0], track.y[0], track.heading[0]])
    c, s = np.cos(pose[2]), np.sin(pose[2])
    box = np.array([[.25, -.05], [.35, -.05], [.35, .05], [.25, .05]])
    track.obstacles = [box @ np.array([[c, s], [-s, c]]) + pose[:2]]
    sensor = Lidar(track, mount_x=0., noise_std=.03, rng=np.random.default_rng(33))
    raw = sensor.scan(*pose)
    row = MapLabeler(track).at(np.zeros(9), pose, sensor)
    assert row['cnn_hit'][540] == 3
    assert row['cnn_forward_m'] == pytest.approx(.25)
    assert row['cnn_forward_m'] != pytest.approx(raw[540])
    np.testing.assert_allclose(row['cnn_obstacle_xy'], [.30, 0.], atol=1e-8)
