"""
track — 기준선 트랙 (prep_*.csv: s,x,y,heading,curvature,track_width[,w_right,w_left]) 과 Frenet 변환.

  mlcs_mpc/src/mlcs_mpc/mlcs_mpc/hmpc_core.py 의 Track 그대로 + 이름으로 읽기·heading_at·관측용 헬퍼.
  n 은 왼쪽이 +, mu = ψ − 선 heading. 닫힌 트랙.

  포함 트랙 (tracks/):  o_track (연구실 O자, 12.3 m, 폭 0.5)   s_track   1108_7_track_mocap (로비 mocap)
                        comp1_track (대회장)   biglab
"""
import glob
import math
import os

import numpy as np

TRACK_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tracks')


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Track:
    """prep_*.csv (s,x,y,heading,curvature,track_width). 닫힌 트랙."""

    def __init__(self, path):
        d = np.genfromtxt(path, delimiter=',', names=True)
        # 지점별 벽 폭 (MPCC 경계). maptrack --walls 가 쓴다. 없으면 track_width 의 반씩.
        walls = 'w_left' in d.dtype.names
        left, right = (d['w_left'], d['w_right']) if walls else (d['track_width'] / 2.0,) * 2
        self._init_geometry(d['s'], d['x'], d['y'], d['heading'], d['curvature'], left, right)
        self.has_walls = walls

    @classmethod
    def from_arrays(cls, s, x, y, heading, kappa, w_left, w_right):
        track = cls.__new__(cls)
        track._init_geometry(s, x, y, heading, kappa, w_left, w_right)
        return track

    def _init_geometry(self, s, x, y, heading, kappa, w_left, w_right):
        self.s, self.x, self.y = s, x, y
        self.heading, self.kappa = heading, kappa
        self.w_left, self.w_right = w_left, w_right
        self.has_walls = True
        close = math.hypot(self.x[0] - self.x[-1], self.y[0] - self.y[-1])
        self.length = float(self.s[-1] + close)
        if close < 1e-6:    # 저자 전처리는 끝점을 시작점과 겹쳐 둔다
            self.s, self.x, self.y = self.s[:-1], self.x[:-1], self.y[:-1]
            self.heading, self.kappa = self.heading[:-1], self.kappa[:-1]
            self.w_left, self.w_right = self.w_left[:-1], self.w_right[:-1]
        self.n = len(self.s)
        self.map_info = None
        self.obstacles = []
        self.bumps = np.zeros((self.n, 2))
        self.plan_left, self.plan_right = self.w_left, self.w_right
        self.start_s = self.s
        self.last = None
        self.s_cont = None

    def kappa_at(self, s):
        q = np.mod(s, self.length)
        return np.interp(q, np.r_[self.s, self.length], np.r_[self.kappa, self.kappa[0]])

    def bounds_at(self, s, margin):
        """n 의 [하한, 상한] = [-(오른쪽 폭 - margin), 왼쪽 폭 - margin]. n 은 왼쪽 +."""
        return self._bounds(s, margin, self.w_left, self.w_right)

    def planning_bounds(self, s, margin):
        """독립 장애물을 우회하는 단일 통로. 센서와 충돌 판정에는 물리 벽만 쓴다."""
        return self._bounds(s, margin, self.plan_left, self.plan_right)

    def _bounds(self, s, margin, left, right):
        q = np.mod(s, self.length)
        S = np.r_[self.s, self.length]
        wl = np.interp(q, S, np.r_[left, left[0]])
        wr = np.interp(q, S, np.r_[right, right[0]])
        return -(wr - margin), wl - margin

    def bounds_asym(self, s, margin, inner=None, outer=None, k_full=1.0):
        """bounds_at 과 같은데 코너 안쪽·바깥쪽 여유를 따로 (11-14 대회장: 차 앞모서리가 안쪽 벽에 닿음).
        여유 = margin + (inner 또는 outer − margin) × min(|κ| / k_full, 1). κ > 0 (왼쪽 커브) 이면 왼쪽이 안쪽.
        inner·outer 가 None 이면 margin 그대로 (= bounds_at)."""
        if inner is None and outer is None:
            return self.bounds_at(s, margin)
        inner = margin if inner is None else inner
        outer = margin if outer is None else outer
        q = np.mod(s, self.length)
        S = np.r_[self.s, self.length]
        wl = np.interp(q, S, np.r_[self.w_left, self.w_left[0]])
        wr = np.interp(q, S, np.r_[self.w_right, self.w_right[0]])
        k = self.kappa_at(q)
        w = np.clip(np.abs(k) / k_full, 0.0, 1.0)
        m_in, m_out = margin + (inner - margin) * w, margin + (outer - margin) * w
        m_l = np.where(k > 0, m_in, m_out)
        m_r = np.where(k > 0, m_out, m_in)
        return -(wr - m_r), wl - m_l

    def xy(self, s, n):
        """(s, n) → (x, y). 선 위 점에서 왼쪽 법선 방향으로 n. 시각화용 (점 사이는 선형 보간)."""
        q = np.mod(s, self.length)
        S = np.r_[self.s, self.length]
        x = np.interp(q, S, np.r_[self.x, self.x[0]])
        y = np.interp(q, S, np.r_[self.y, self.y[0]])
        h = np.interp(q, S, np.unwrap(np.r_[self.heading, self.heading[0]]))
        return x - np.sin(h) * n, y + np.cos(h) * n

    def _nearest(self, x, y):
        if self.last is None:
            i = int(np.argmin((self.x - x) ** 2 + (self.y - y) ** 2))
        else:
            # 전 구간을 찾으면 트랙이 가까이 지나는 곳으로 점프할 수 있다.
            idx = (self.last + np.arange(-5, 15)) % self.n
            i = int(idx[np.argmin((self.x[idx] - x) ** 2 + (self.y[idx] - y) ** 2)])
        self.last = i
        return i

    def frenet(self, x, y, yaw):
        """(s_연속, n, mu). n 은 왼쪽이 +. s 는 랩을 넘어도 끊기지 않는다."""
        # ★ 점 간격이 20 cm 라 가장 가까운 점의 heading 을 그대로 쓰면 곡선에서 mu 가 점을
        #   지날 때마다 약 0.2 rad 씩 튄다. 이웃 점과 보간한다.
        i = self._nearest(x, y)
        dx, dy = x - self.x[i], y - self.y[i]
        h = self.heading[i]
        along = math.cos(h) * dx + math.sin(h) * dy
        j = (i + 1) % self.n if along >= 0 else (i - 1) % self.n
        gap = abs(self.length - abs(self.s[j] - self.s[i])) if abs(j - i) > 1 \
            else abs(self.s[j] - self.s[i])
        frac = min(abs(along) / max(gap, 1e-6), 1.0)
        h = h + frac * wrap(self.heading[j] - h)
        s = self.s[i] + math.cos(h) * dx + math.sin(h) * dy
        n = -math.sin(h) * dx + math.cos(h) * dy
        if self.s_cont is None:
            self.s_cont = float(s)
        else:
            self.s_cont += wrap((s - self.s_cont) * 2 * math.pi / self.length) \
                * self.length / (2 * math.pi)
        return self.s_cont, float(n), wrap(yaw - h)

    def reset(self):
        self.last = None
        self.s_cont = None


    # ── 추가 (yax_twin) ──────────────────────────────────────────────────
    @classmethod
    def load(cls, name_or_path):
        """'o_track' 같은 이름, CSV 또는 맵 형상이 들어 있는 NPZ 경로."""
        if os.path.exists(name_or_path):
            if str(name_or_path).lower().endswith('.npz'):
                from .random_map import load_map
                return load_map(name_or_path)
            return cls(name_or_path)
        p = os.path.join(TRACK_DIR, f'prep_{name_or_path}.csv')
        if not os.path.exists(p):
            raise FileNotFoundError(f'{name_or_path}: 있는 트랙 {available_tracks()}')
        return cls(p)

    def heading_at(self, s):
        q = np.mod(s, self.length)
        S = np.r_[self.s, self.length]
        h = np.unwrap(np.r_[self.heading, self.heading[0]])
        return np.interp(q, S, h)

    def lookahead_kappa(self, s, distances):
        """s 앞 distances [m] 의 곡률 — 관측 벡터용."""
        return self.kappa_at(s + np.asarray(distances, float))


def available_tracks():
    return sorted(os.path.basename(p)[5:-4] for p in glob.glob(os.path.join(TRACK_DIR, 'prep_*.csv')))
