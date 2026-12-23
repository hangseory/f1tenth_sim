"""MLCS PoseKF + rigid-body pivot to rear axle transform, offline and online."""
import math
import numpy as np

from .mocap_health import PoseHealth


class PoseKF:
    """정속도 모델 칼만 필터 (축 하나당 [위치, 속도]).

    x축/y축/yaw 를 각각 독립으로 돌린다. 실제로는 비홀로노믹 구속 때문에
    완전 독립이 아니지만, mocap 측정 노이즈가 워낙 작아서 축간 상관을
    모델링해 얻는 이득보다 구현/튜닝 단순함이 크다.
    """

    def __init__(self, q_pos=0.01, q_vel=1.0, r_meas=1e-4):
        self.x = np.zeros(2)          # [위치, 속도]
        self.P = np.eye(2) * 1.0
        self.Q = np.diag([q_pos, q_vel])
        self.R = r_meas
        self.init = False

    def reset(self, z):
        self.x = np.array([z, 0.0])
        self.P = np.eye(2) * 1.0
        self.init = True

    def update(self, z, dt):
        if not self.init:
            self.reset(z)
            return self.x.copy()

        F = np.array([[1.0, dt], [0.0, 1.0]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q * dt

        # 측정 갱신 (위치만 관측)
        H = np.array([1.0, 0.0])
        y = z - H @ self.x
        S = H @ self.P @ H + self.R
        K = self.P @ H / S
        self.x = self.x + K * y
        self.P = (np.eye(2) - np.outer(K, H)) @ self.P
        return self.x.copy()


class RearPose:
    """Offset is the vector from the Motive pivot to rear axle in body axes."""

    def __init__(self, offset_x, offset_y, yaw_offset):
        self.offset = (offset_x, offset_y, yaw_offset)
        self.health = PoseHealth()
        self.filters = [PoseKF() for _ in range(3)]
        self.angle = None

    def update(self, stamp, dt, pose):
        x, y, z, qx, qy, qz, qw = pose
        norm = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
        if not all(map(math.isfinite, pose)) or not 0.95 < norm < 1.05:
            self.angle = None
            return (None,) * 6, (x, y, None), False
        valid, _ = self.health.update(stamp, *pose)
        heading = math.atan2(2*(qw*qz + qx*qy), norm*norm - 2*(qy*qy + qz*qz))
        dx, dy, angle = self.offset
        yaw = math.remainder(heading + angle, 2*math.pi)
        c, s = math.cos(yaw), math.sin(yaw)
        rear = (x + c*dx - s*dy, y + s*dx + c*dy, yaw)
        if not valid or dt < 0 or dt > 0.05:
            self.angle = None
        if self.angle is None:
            for f, v in zip(self.filters, rear):
                f.reset(v)
            self.angle = yaw if valid else None
            velocity = (None, None, None)
        else:
            self.angle += math.remainder(yaw - self.angle, 2*math.pi)
            vx, vy, r = (f.update(v, dt)[1] for f, v in
                         zip(self.filters, (rear[0], rear[1], self.angle)))
            velocity = (c*vx + s*vy, -s*vx + c*vy, r)
        return rear + velocity, (x, y, heading), valid
