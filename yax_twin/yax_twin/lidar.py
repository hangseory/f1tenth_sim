"""
lidar — 트랙 벽에 쏘는 2D 라이다 (실차 Hokuyo UST-10LX 기본값).

  실차: 270°, 0.25° 간격 (1081 빔), 40 Hz, 0.06~10 m, 정확도 ±40 mm (제조사 사양)
        장착 위치 base_link(뒤축 중심) 앞 0.27 m (mlcs_mpc lidar_obstacles.py 의 laser_xy_yaw)
        → 무게중심 기준 0.27 − lr = 0.11384 m 앞

  벽 = 트랙 선에서 왼쪽 w_left, 오른쪽 w_right 떨어진 폴리라인 (w_* 열이 없으면 track_width/2).
  ★ 실제 경기장 벽 모양·재질·반사 없음, 상대 차 없음. E2E 학생 입력의 '기하' 만 맞춘다.

    lid = Lidar(track)
    ranges = lid.scan(X, Y, psi)       # 무게중심 전역 pose (Plant.pose())
"""
import numpy as np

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
        self.segs = self._walls(wall_offset)

    def _walls(self, off):
        """벽 선분 (M, 4) = [x0, y0, x1, y1]. off > 0 이면 벽을 바깥으로 (실제 벽이 차선 밖일 때)."""
        t = self.track
        segs = []
        for sign, w in ((+1, t.w_left), (-1, t.w_right)):
            x, y = t.xy(t.s, sign * (w + off))
            P = np.stack([x, y], 1)
            Q = np.roll(P, -1, axis=0)
            segs.append(np.hstack([P, Q]))
        return np.vstack(segs)

    def scan(self, X, Y, psi):
        ox = X + self.mount_x * np.cos(psi) - self.mount_y * np.sin(psi)
        oy = Y + self.mount_x * np.sin(psi) + self.mount_y * np.cos(psi)
        a = psi + self.angles
        dx, dy = np.cos(a)[:, None], np.sin(a)[:, None]          # (B,1)
        x0, y0, x1, y1 = (self.segs[:, i][None, :] for i in range(4))
        ex, ey = x1 - x0, y1 - y0                                  # (1,M)
        wx, wy = x0 - ox, y0 - oy
        den = dx * ey - dy * ex                                    # (B,M)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (wx * ey - wy * ex) / den                          # 빔 방향 거리
            u = (wx * dy - wy * dx) / den                          # 선분 위 위치 [0,1]
        hit = (np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
        t = np.where(hit, t, np.inf)
        r = t.min(axis=1)
        if self.noise_std > 0:
            r = r + self.rng.normal(0, self.noise_std, r.shape)
        r = np.where(np.isfinite(r), r, self.range_max)
        return np.clip(r, self.range_min, self.range_max)
