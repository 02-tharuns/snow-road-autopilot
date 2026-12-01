"""Vehicle control: pure-pursuit steering + PID speed control.

Vehicle frame: x forward, y right (metres). CARLA steer: -1 (full left) .. +1 (full right).
"""
import math

import numpy as np


class PurePursuit:
    def __init__(self, wheelbase=2.9, max_steer_deg=70.0, k=0.5, base=4.0, l_min=6.0, l_max=14.0):
        self.wb, self.max_steer = wheelbase, max_steer_deg
        self.k, self.base, self.l_min, self.l_max = k, base, l_min, l_max
        self.target = None

    def steer(self, center, speed_mps):
        """center: (N,2) lane-centre points. Returns CARLA steer value in [-1, 1]."""
        if center is None or len(center) < 2:
            self.target = None
            return None
        L = float(np.clip(self.k * speed_mps + self.base, self.l_min, self.l_max))
        dist = np.hypot(center[:, 0], center[:, 1])
        idx = int(np.argmax(dist >= L)) if (dist >= L).any() else len(center) - 1
        x, y = center[idx]
        self.target = (x, y)
        ld = max(math.hypot(x, y), 1e-3)
        alpha = math.atan2(y, x)
        delta = math.atan2(2.0 * self.wb * math.sin(alpha), ld)       # front-wheel angle (rad)
        return float(np.clip(math.degrees(delta) / self.max_steer, -1.0, 1.0))


class SpeedPID:
    def __init__(self, kp=0.35, ki=0.05, kd=0.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.integral, self.prev = 0.0, 0.0

    def step(self, target_mps, speed_mps, dt):
        err = target_mps - speed_mps
        self.integral = float(np.clip(self.integral + err * dt, -5.0, 5.0))
        u = self.kp * err + self.ki * self.integral + self.kd * (err - self.prev) / max(dt, 1e-3)
        self.prev = err
        if u >= 0:
            return float(min(u, 0.75)), 0.0      # throttle, brake
        return 0.0, float(min(-u, 1.0))


def curve_speed(center, a_lat=1.5, horizon=20.0, window=5.0, v_min=3.0, v_max=30.0):
    """Highest safe speed (m/s) for the sharpest bend within `horizon` metres of the lane centre.

    v = sqrt(a_lat * R): a_lat is the sideways acceleration we allow (low, because of snow)."""
    if center is None or len(center) < 4:
        return None
    pts = np.asarray(center, dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    pts = pts[s <= horizon]
    if len(pts) < 4:
        return None
    d = np.diff(pts, axis=0)
    th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    step = float(np.median(np.linalg.norm(d, axis=1))) or 0.5
    k = max(1, int(round(window / step)))
    if len(th) <= k:
        kappa = abs(th[-1] - th[0]) / max(step * (len(th) - 1), 1e-3)
    else:
        kappa = float(np.max(np.abs(th[k:] - th[:-k]))) / (k * step)
    if kappa < 1e-4:
        return v_max
    return float(np.clip(np.sqrt(a_lat / kappa), v_min, v_max))
