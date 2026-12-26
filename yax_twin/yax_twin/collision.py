"""LiDAR와 충돌 판정에 공통으로 쓰는 실제 벽과 장애물 경계."""
import numpy as np


def contours(track, wall_offset=0.0):
    """왼쪽 벽, 오른쪽 벽, 각 장애물 순서로 닫힌 경계의 꼭짓점을 반환한다."""
    walls = [np.column_stack(track.xy(track.s, n)) for n in
             (track.w_left + wall_offset, -track.w_right - wall_offset)]
    return walls + list(getattr(track, 'obstacles', ()))


class BodyCollision:
    """평면에서 차체 직사각형과 정적 장애물 및 벽의 접촉을 검사한다."""

    def __init__(self, track, car, margin):
        outlines = contours(track)
        self.p = np.vstack(outlines)
        self.q = np.vstack([np.roll(points, -1, axis=0) for points in outlines])
        self.ids = np.repeat(np.arange(len(outlines)), [len(points) for points in outlines])
        g = car.raw['geometry']
        front = g['lf'] + g['front_overhang']
        rear = g['lr'] + g['rear_overhang']
        self.offset = (front - rear) * 0.5
        self.half = np.array([(front + rear) * 0.5, max(margin, g['vehicle_width'] * 0.5)])

    def intersects(self, pose):
        x, y, yaw = pose
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s], [s, c]])
        center = np.array([x, y]) + self.offset * rotation[:, 0]
        p = (self.p - center) @ rotation
        q = (self.q - center) @ rotation

        # 분리축 검사. 차체 앞뒤·좌우 방향과 각 선분의 법선 방향으로 투영한다.
        mid = (p + q) * 0.5
        dx, dy = ((q - p) * 0.5).T
        hx, hy = self.half
        ax, ay = mid.T
        eps = 1e-10
        overlap = ((np.abs(ax) <= hx + np.abs(dx) + eps)
                   & (np.abs(ay) <= hy + np.abs(dy) + eps)
                   & (np.abs(ax * dy - ay * dx) <= hx * np.abs(dy) + hy * np.abs(dx) + eps))
        if overlap.any():
            return True

        # 경계와 만나지 않아도 차체 전체가 도로 밖이거나 장애물 안일 수 있다.
        # 차체 중심에서 +x 방향으로 각 경계를 홀수 번 통과하면 그 경계 안이다.
        crossings = (p[:, 1] > 0) != (q[:, 1] > 0)
        a, b = p[crossings].T
        right = (a - b * dx[crossings] / dy[crossings]) > 0
        inside = np.bincount(self.ids[crossings][right], minlength=2) % 2
        return bool(inside[0] == inside[1] or inside[2:].any())
