"""랜덤 트랙의 재현성, 실제 형상과 MPC 통로 분리, 시점별 지도 정답 검증."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yax_twin import Track, load_car  # noqa: E402
from yax_twin.collision import BodyCollision  # noqa: E402
from yax_twin.lidar import Lidar  # noqa: E402
from yax_twin.probes import history_indices, action_batch  # noqa: E402
from yax_twin.random_map import generate_track, map_fields, SHAPES  # noqa: E402
from yax_twin.teacher import make_parser, collect  # noqa: E402


@pytest.mark.parametrize('family', SHAPES[1:])
def test_generated_geometry(tmp_path, family):
    track = generate_track(8, shape=family, obstacles=3, protrusions=4)
    assert track.start_s[0] == 0 and np.all(np.diff(track.s) > 0)
    assert len(track.obstacles) == 3
    assert len(track.map_info['protrusions']) == 4
    assert track.bumps.max() > 0
    assert np.max(np.abs(track.kappa)) < 0.87
    if family == 'stadium':
        assert (track.kappa == 0).sum() > 80
    assert np.min(track.plan_left + track.plan_right) >= 0.48
    assert np.all(track.plan_left <= track.w_left)
    assert np.all(track.plan_right <= track.w_right)
    assert np.allclose(track.xy(track.length, 0.0), track.xy(0.0, 0.0))
    body = BodyCollision(track, load_car(), 0.14)
    for s in track.start_s[::9]:
        assert not body.intersects((*track.xy(s, 0.0), track.heading_at(s)))
    for polygon, obj in zip(track.obstacles, track.map_info['objects']):
        s, n = obj['s'], obj['n']
        lo, hi = track.bounds_at(s, 0)
        assert lo < n < hi
        a, b = track.planning_bounds(s, 0.16)
        assert a < b and not a <= n <= b
        assert body.intersects((*polygon.mean(axis=0), track.heading_at(s)))
    fields = map_fields(track)
    np.savez_compressed(tmp_path / 'map.npz', **fields)
    restored = map_fields(Track.load(tmp_path / 'map.npz'))
    for key in fields:
        np.testing.assert_array_equal(restored[key], fields[key])


def test_map_switches_and_reproducibility():
    clean = generate_track(1, roughness=0, obstacles=0, protrusions=0)
    assert not clean.obstacles and not clean.bumps.any()
    assert not np.ptp(clean.w_left) and not np.ptp(clean.w_right)
    assert map_fields(clean)['obstacle_xy'].shape == (0, 2)
    a, b, c = [generate_track(seed) for seed in [10, 10, 11]]
    assert map_fields(a)['map_id'] == map_fields(b)['map_id'] != map_fields(c)['map_id']
    for kwargs in [dict(roughness=-1), dict(obstacles=-1), dict(shape='oops')]:
        with pytest.raises(ValueError):
            generate_track(0, **kwargs)


def test_cnn_labels_aligned_before_step(tmp_path):
    class Straight:
        def __init__(self, car, track, N, **kw):
            self.N = N

        def reset(self):
            pass

        def solve(self, x):
            states = np.tile(x[:, None], (1, self.N + 1))
            u = np.tile([[1.3], [0.08]], (1, self.N))
            return u[:, 0], dict(X=states, U=u, ok=True)

    args = make_parser().parse_args(
        ['--track', 'random', '--map-seed', '8', '--fixed-start', '--max-steps', '6', '--episodes', '2']
    )
    d = collect(args, mpc_factory=Straight)
    assert d['map_seed'] == 8 and d['cnn_geometry'].shape == (12, 7, 10)
    assert d['cnn_hit'].shape == d['lidar'].shape == (12, 1081)
    log = tmp_path / 'run.npz'
    np.savez_compressed(log, **d)
    track = Track.load(log)
    sensor = Lidar(track, noise_std=0)
    assert d['map_id'] == map_fields(track)['map_id']
    for i, pose in enumerate(d['pose']):
        sensor.scan(*pose)
        np.testing.assert_array_equal(sensor.last_hit, d['cnn_hit'][i])
        assert sensor.last_ranges[540] == pytest.approx(d['cnn_forward_m'][i], abs=2e-5)
    s = d['x'][:, 0, None] + d['cnn_lookahead_m']
    np.testing.assert_allclose(d['cnn_geometry'][:, :, 0], track.kappa_at(s), atol=1e-6)
    batch = action_batch(d, history_indices(d, 3))
    assert set(batch) == {'row', 'motion', 'lidar', 'u'}
    assert batch['lidar'].shape == (8, 3, 1081)
