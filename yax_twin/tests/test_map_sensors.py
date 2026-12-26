"""같은 정적 물체를 LiDAR, 충돌 판정, 시작 위치 선택이 일관되게 처리하는지 검사한다."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yax_twin import Track, load_car  # noqa: E402
from yax_twin.collision import BodyCollision  # noqa: E402
from yax_twin.env import YaxRaceEnv  # noqa: E402
from yax_twin.lidar import Lidar  # noqa: E402


def box(x, y, radius=0.05):
    return np.array([[x-radius, y-radius], [x+radius, y-radius],
                     [x+radius, y+radius], [x-radius, y+radius]])


@pytest.fixture
def track(tmp_path):
    # 반지름 4 m인 원형 트랙. 출발점은 (0, 0), 출발 방향은 +x다.
    theta = np.linspace(0, 2*np.pi, 256, endpoint=False)
    data = np.column_stack((4*theta, 4*np.sin(theta), 4*(1-np.cos(theta)),
                            theta, np.full_like(theta, .25), np.full_like(theta, 1.2)))
    csv = tmp_path / 'circle.csv'
    np.savetxt(csv, data, delimiter=',', header='s,x,y,heading,curvature,track_width', comments='')
    tr = Track(csv)
    tr.map_info = {}
    tr.start_s = np.array([0., 8., 14.])
    tr.obstacles = []
    return tr


def test_hit_ids_and_occlusion(track):
    track.obstacles = [box(1.6, 0), box(1., 0)]
    lidar = Lidar(track, mount_x=0., fov_deg=180, n_beams=3, noise_std=.03,
                  rng=np.random.default_rng(0))
    observed = lidar.scan(0., 0., 0.)
    first_hit = lidar.last_hit
    assert first_hit.dtype == np.int16
    np.testing.assert_array_equal(first_hit, [2, 4, 1])
    np.testing.assert_allclose(lidar.last_ranges, [.6, .95, .6])
    assert not np.allclose(observed, lidar.last_ranges)
    lidar.range_max = .8
    lidar.scan(0., 0., 0.)
    assert lidar.last_hit[1] == 0 and np.isinf(lidar.last_ranges[1])
    assert first_hit[1] == 4  # 이전 프레임의 라벨을 덮어쓰지 않는다.


def test_sparse_intersections_match_all_rays(track):
    track.obstacles = [box(1.6, 0), box(-.9, 0)]
    lidar = Lidar(track, mount_x=0., n_beams=181, fov_deg=360)
    # ±π 부근의 장애물과 여러 자세에서 각 빔을 모든 선분에 쏴서 비교한다.
    x0, y0, x1, y1 = lidar.segs.T
    ex, ey = x1 - x0, y1 - y0
    for yaw in [0., .6, -2., np.pi, 21.3]:
        a = lidar.angles[:, None] + yaw
        dx, dy = np.cos(a), np.sin(a)
        den = dx * ey - dy * ex
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (x0 * ey - y0 * ex) / den
            u = (x0 * dy - y0 * dx) / den
        dist = np.where((np.abs(den) > 1e-12) & (t > 0) & (u >= -1e-12) & (u <= 1+1e-12), t, np.inf)
        expected = dist.min(axis=1)
        np.testing.assert_allclose(lidar.scan(0., 0., yaw), expected)
        np.testing.assert_array_equal(lidar.last_hit, lidar.ids[dist.argmin(axis=1)])


def test_front_rear_and_rotated_body(track):
    car = load_car('car1')
    track.obstacles = [box(.27, 0, .01)]
    hit = BodyCollision(track, car, 0.)
    assert hit.intersects((0., 0., 0.))  # 앞 범퍼
    assert not hit.intersects((0., 0., np.pi))  # 뒤 범퍼
    assert not hit.intersects((0., 0., np.pi/2))
    assert not hit.intersects((0., .38, 0.))
    assert hit.intersects((0., .38, np.pi/2))  # 회전한 앞 범퍼가 벽과 접촉
    assert hit.intersects((0., -1., 0.))  # 외벽 밖
    assert hit.intersects((0., 4., 0.))  # 내벽 안
    track.obstacles = [box(0., 0., .35)]
    assert BodyCollision(track, car, .14).intersects((0., 0., 0.))  # 차체 전체가 물체 안


def test_generated_env_start_and_contact(track):
    track.obstacles = [box(.31, 0., .01)]
    env = YaxRaceEnv(track=track, obs='both', lidar_noise=0., car=load_car('car1'))
    starts = []
    for seed in range(8):
        env.reset(seed=seed)
        starts.append(env.s_start)
        assert env.s_start in track.start_s
    assert len(set(starts)) > 1
    obs, _ = env.reset(options={'s': 0., 'vx': 1.})
    assert obs['lidar'][540] == pytest.approx(.3 - env.lidar.mount_x)
    assert not env.body_collision.intersects(env.plant.pose())
    _, _, terminal, _, info = env.step([0., 0.])
    assert terminal and info['crashed']
    env.reset(options={'s': 2.5})
    assert env.s_start == 2.5
