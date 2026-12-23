"""MLCS data_logger CSV layout and latest-sample collection, adapted for passive recording."""
import csv
import math

from .mocap_bridge import RearPose


COLUMNS = [
    'time',            # 첫 mocap 프레임 기준 경과 (초)
    'dt',              # 직전 프레임과의 간격
    'stamp',           # mocap 원본 스탬프 (절대)
    # 뒤축 기준 위치 및 KF 속도
    'x', 'y', 'yaw',
    'vx_kf', 'vy_kf', 'yaw_rate_kf',
    # ── 명령 ─────────────────────────────────────────────
    'cmd_speed', 'cmd_steer',     # mux 출력
    # ── VESC 내부 상태 ───────────────────────────────────
    'motor_rpm',       # 전기적 RPM (speed 필드)
    'motor_iq',        # q축 전류 — 논문이 기록한 항목
    'motor_current',   # 모터 전류 (avg)
    'duty_cycle',
    'voltage',
    'servo_position',  # 조향 서보 지령 (0~1)
    'recv', 'cmd_recv', 'vesc_recv', 'servo_recv',
    'marker_x', 'marker_y', 'marker_yaw', 'valid'
]


class DataLogger:
    """One row per pose. Retain raw values, gaps and receipt times for offline checks."""

    def __init__(self, stream, site):
        self.writer = csv.writer(stream)
        self.writer.writerow(COLUMNS)
        self.bridge = RearPose(**site['marker_to_rear'])
        self.max_age = site['max_age_s']
        self.latest = {}
        self.start = self.prev = None
        self.rows = self.complete = self.rejected = 0

    def receive(self, name, now, *values):
        self.latest[name] = (now, values)

    def _sample(self, name, now, size):
        when, values = self.latest.get(name, (None, ()))
        if when is None or not 0 <= now - when <= self.max_age:
            return None, (None,) * size
        return when, values

    def pose(self, stamp, recv, pose):
        if not math.isfinite(stamp) or (self.prev is not None and stamp <= self.prev):
            self.rejected += 1
            return
        if self.start is None:
            self.start = stamp
        dt = 0.0 if self.prev is None else stamp - self.prev
        self.prev = stamp
        state, marker, valid = self.bridge.update(stamp, dt, pose)
        tc, cmd = self._sample('cmd', recv, 2)
        tv, vesc = self._sample('vesc', recv, 5)
        ts, servo = self._sample('servo', recv, 1)
        self.writer.writerow([stamp-self.start, dt, stamp, *state, *cmd, *vesc, *servo,
                              recv, tc, tv, ts, *marker, int(valid)])
        self.rows += 1
        if valid and tc is not None and tv is not None:
            self.complete += 1
