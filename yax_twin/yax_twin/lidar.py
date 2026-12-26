"""
lidar — 트랙 벽에 쏘는 2D 라이다 (실차 Hokuyo UST-10LX 기본값).

  실차: 270°, 0.25° 간격 (1081 빔), 40 Hz, 0.06~10 m, 정확도 ±40 mm (제조사 사양)
        장착 위치 base_link(뒤축 중심) 앞 0.27 m (mlcs_mpc lidar_obstacles.py 의 laser_xy_yaw)
        → 무게중심 기준 0.27 − lr = 0.11384 m 앞

  벽 = 트랙 선에서 왼쪽 w_left, 오른쪽 w_right 떨어진 폴리라인 (w_* 열이 없으면 track_width/2).
  생성 맵의 정적 장애물도 같은 선분 교차로 판정한다. 재질과 반사는 모델링하지 않는다.
  scan 후 last_hit은 빔별 첫 대상(0 범위 밖, 1 좌벽, 2 우벽, 3+i 장애물 i),
  last_ranges는 잡음 없는 거리(m, 미검출은 inf)다. 둘 다 사후 분석용이다.

    lid = Lidar(track)
    ranges = lid.scan(X, Y, psi)       # 무게중심 전역 pose (Plant.pose())
"""
import numpy as np

from .collision import contours
from .params import load_car


class Lidar:
    def __init__(self, track, n_beams=1081, fov_deg=270.0, range_min=0.06, range_max=10.0,
                 mount_x=None, lr=None, noise_std=0.0, wall_offset=0.0, rng=None, car=None):
        self.track = track
        self.angles = np.deg2rad(np.linspace(-fov_deg / 2, fov_deg / 2, n_beams))
        self.range_min, self.range_max = range_min, range_max
        car = car or load_car()
        lidar = car.raw.get('lidar', {})
        lr = car.param('lr') if lr is None else lr
        self.mount_x = lidar.get('x_from_rear', 0.27) - lr if mount_x is None else mount_x
        self.mount_y = lidar.get('y', 0.0)
        self.noise_std = noise_std
        self.rng = rng or np.random.default_rng()
        outlines = contours(track, wall_offset)
        self.segs = np.vstack([np.hstack([p, np.roll(p, -1, axis=0)]) for p in outlines])
        self.ids = np.repeat(np.arange(1, len(outlines) + 1, dtype=np.int16),
                             [len(p) for p in outlines])

    def _candidates(self, ox, oy, psi):
        """선분 양 끝 사이의 작은 각 구간에 들어오는 빔만 교차 검사한다."""
        x0, y0, x1, y1 = self.segs.T
        a = np.arctan2(y0 - oy, x0 - ox) - psi
        b = np.arctan2(y1 - oy, x1 - ox) - psi
        a = (a + np.pi) % (2 * np.pi) - np.pi
        b = a + ((b - a + np.pi) % (2 * np.pi) - np.pi)
        # ±π 경계를 넘는 짧은 선분이 양쪽 끝 빔에 모두 잡힐 수 있다.
        offsets = np.array([-2*np.pi, 0., 2*np.pi])[:, None]
        lo = (np.minimum(a, b) + offsets).ravel()
        hi = (np.maximum(a, b) + offsets).ravel()
        start = np.searchsorted(self.angles, lo - 1e-12)
        count = np.searchsorted(self.angles, hi + 1e-12) - start
        spans = np.repeat(np.arange(len(count)), count)
        rays = np.arange(len(spans)) + (start + count - np.cumsum(count))[spans]
        return rays, spans % len(a)

    def scan(self, X, Y, psi):
        ox = X + self.mount_x * np.cos(psi) - self.mount_y * np.sin(psi)
        oy = Y + self.mount_x * np.sin(psi) + self.mount_y * np.cos(psi)
        rays, edges = self._candidates(ox, oy, psi)
        a = psi + self.angles[rays]
        dx, dy = np.cos(a), np.sin(a)
        x0, y0, x1, y1 = self.segs[edges].T
        ex, ey = x1 - x0, y1 - y0
        wx, wy = x0 - ox, y0 - oy
        den = dx * ey - dy * ex                                    # (B,M)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (wx * ey - wy * ex) / den
            u = (wx * dy - wy * dx) / den
        hit = (np.abs(den) > 1e-12) & (t > 0) & (u >= -1e-12) & (u <= 1 + 1e-12)
        r = np.full(len(self.angles), np.inf)
        np.minimum.at(r, rays[hit], t[hit])
        nearest = hit & (t == r[rays]) & (t >= self.range_min) & (t <= self.range_max)
        self.last_hit = np.zeros(len(r), dtype=np.int16)
        self.last_hit[rays[nearest]] = self.ids[edges[nearest]]
        self.last_ranges = np.where(self.last_hit != 0, r, np.inf)
        if self.noise_std > 0:
            r = r + self.rng.normal(0, self.noise_std, r.shape)
        r = np.where(np.isfinite(r), r, self.range_max)
        return np.clip(r, self.range_min, self.range_max)
