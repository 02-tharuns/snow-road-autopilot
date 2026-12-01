"""Cubic Bézier curves for lane boundaries, following the SnowyLane paper.

    B(t) = (1-t)^3 P0 + 3(1-t)^2 t P1 + 3(1-t) t^2 P2 + t^3 P3          (paper eq. 1)
    T(t) = dB/dt,  N(t) = normal of T                                   (paper eq. 5-7)
    B_shifted(t) = B(t) + d * N(t)                                      (paper eq. 8-9)

Points are in the vehicle frame: x forward, y right (metres).
"""
import numpy as np


def bernstein(t):
    t = np.asarray(t, dtype=np.float64)[:, None]
    return np.hstack([(1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3])


def fit(points):
    """Least-squares cubic Bézier through ordered points (N,2), N >= 4. Returns control points (4,2)."""
    p = np.asarray(points, dtype=np.float64)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(seg)])
    t = t / max(t[-1], 1e-6)                           # chord-length parameterisation
    ctrl, *_ = np.linalg.lstsq(bernstein(t), p, rcond=None)
    return ctrl


def evaluate(ctrl, n=60):
    return bernstein(np.linspace(0, 1, n)) @ ctrl


def tangent(ctrl, n=60):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = ctrl
    return 3 * ((1 - t) ** 2 * (p1 - p0) + 2 * (1 - t) * t * (p2 - p1) + t ** 2 * (p3 - p2))


def shift(ctrl, d, n=60):
    """Offset the curve sideways by d metres (d > 0 = to the right, d < 0 = to the left)."""
    pts, tan = evaluate(ctrl, n), tangent(ctrl, n)
    norm = np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
    right_normal = np.stack([-tan[:, 1], tan[:, 0]], 1) / norm
    return pts + d * right_normal


def resample_y(curve, xs):
    """y of a curve at the given forward distances xs (NaN outside the curve's x-range)."""
    order = np.argsort(curve[:, 0])
    cx, cy = curve[order, 0], curve[order, 1]
    y = np.interp(xs, cx, cy, left=np.nan, right=np.nan)
    return y
