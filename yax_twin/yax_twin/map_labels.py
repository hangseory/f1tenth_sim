"""CNN 표현 분석 전용 정답. 제어를 적용하기 전 관측과 같은 시점에 계산한다."""
import numpy as np

from .collision import contours
from .track import wrap


LOOKAHEAD = np.array([0., .25, .5, 1., 1.5, 2., 3.])


def metadata(track):
    """배열 순서와 단위를 로그 자체에서 읽을 수 있게 한다."""
    return dict(
        cnn_lookahead_m=LOOKAHEAD.copy(),
        cnn_geometry_names=np.array(['kappa', 'heading_rel', 'w_left', 'w_right', 'width',
                                     'left_slope', 'right_slope', 'bump_left', 'bump_right',
                                     'asymmetry']),
        cnn_geometry_units=np.array(['1/m', 'rad', 'm', 'm', 'm', 'rad', 'rad', 'm', 'm', 'm']),
        cnn_hit_codes=np.array(['none', 'left_wall', 'right_wall'] +
                               [f'obstacle_{i}' for i in range(len(track.obstacles))]))


def _centroid(polygon):
    """볼록 다각형의 면적 중심. 원점 이동으로 큰 전역 좌표에서의 오차를 줄인다."""
    a = polygon - polygon[0]
    b = np.roll(a, -1, axis=0)
    weights = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return polygon[0] + weights @ (a + b) / (3 * weights.sum())


class MapLabeler:
    def __init__(self, track):
        self.track = track
        self.centers = [_centroid(np.asarray(p, float)) for p in track.obstacles]
        self.grid = np.r_[track.s, track.length]
        self.bumps = np.vstack((track.bumps, track.bumps[0]))

        # 센서와 동일한 물리 벽 선분의 각도를 해당 기준선 선분에 대해 잰다.
        def bearing(x, y):
            return np.arctan2(np.roll(y, -1) - y, np.roll(x, -1) - x)

        reference = bearing(track.x, track.y)
        left, right = contours(track)[:2]
        self.left = wrap(bearing(*left.T) - reference)
        self.right = wrap(bearing(*right.T) - reference)

    def at(self, x, pose, lidar):
        """현재 LiDAR 스캔을 사용한다. env.step() 이후에는 다음 스캔으로 바뀐다."""
        track = self.track
        q = np.mod(x[0] + LOOKAHEAD, track.length)
        i = np.searchsorted(track.s, q, side='right') - 1
        lo, hi = track.bounds_at(q, 0.)
        left, right = (np.interp(q, self.grid, b) for b in self.bumps.T)
        geometry = np.column_stack((
            track.kappa_at(q), wrap(track.heading_at(q) - pose[2]), hi, -lo, hi - lo,
            self.left[i], self.right[i], left, right, (hi + lo) / 2))

        hits = lidar.last_hit.copy()
        ranges = lidar.last_ranges
        front = np.argmin(np.abs(lidar.angles))
        visible = np.flatnonzero(hits >= 3)
        obstacle, distance = -1, np.nan
        xy = np.full(2, np.nan)
        if visible.size:
            j = visible[np.argmin(ranges[visible])]
            obstacle, distance = int(hits[j]) - 3, ranges[j]
            dx, dy = self.centers[obstacle] - pose[:2]
            c, s = np.cos(pose[2]), np.sin(pose[2])
            xy = np.array([c * dx + s * dy, -s * dx + c * dy])
        return dict(cnn_geometry=geometry, cnn_hit=hits,
                    cnn_forward_m=ranges[front] if hits[front] else np.nan,
                    cnn_obstacle_visible=obstacle >= 0, cnn_obstacle_id=obstacle,
                    cnn_obstacle_range_m=distance, cnn_obstacle_xy=xy)
