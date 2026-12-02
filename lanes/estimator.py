"""Lane-centre estimation from the vision model's class map, using the SnowyLane Bézier method.

1. Warp the class map to a bird's-eye view (x forward, y right, metres).
2. Own-lane cue - the AI's "own lane" area, followed step by step ("lane marching"): start at the car, measure the lane
   ACROSS the current direction of travel, move 1 m along its middle, turn with it, repeat. This works for
   straight roads and sharp (even 90-degree) bends alike. The left/right edge points found this way are
   fitted with Bézier curves and shifted inward by half the lane width (paper eq. 1-9); the two estimates
   are averaged into the lane centre.
3. Road-edge cue - the paper's idea: use road infrastructure. The AI marks road and roadside objects
   (guardrails, poles, signs, kerbs); the right road edge is followed, fitted with a Bézier curve and shifted
   inward to the centre of the RIGHT-hand lane.
   Lane memory: while the AI's own lane and the road edge agree, the distances from our lane centre to the
   left and right road edges are remembered. The AI's "own lane" is simply the lane the camera is in, so when
   the car drifts it follows the car. It is therefore ignored when it covers the whole road, sits in the left
   half, jumps left, or drifts more than ~0.7 m left of the remembered position. The car then holds the
   remembered distance to whichever edge is visible (in a right turn often only the left one).
4. The centre is a polyline (N,2). It is smoothed over time and held briefly if everything fails.
"""
import numpy as np

from lanes import bezier

CLS_ROAD, CLS_EGO, CLS_MARK, CLS_ROADSIDE = 1, 2, 3, 4


def _runs(idx, gap=2):
    """Split sorted indices into contiguous runs."""
    if len(idx) == 0:
        return []
    return np.split(idx, np.where(np.diff(idx) > gap)[0] + 1)


def _resample(poly, step=0.5, max_len=30.0):
    """Polyline -> points every `step` metres of arc length (starting at its first point)."""
    poly = np.asarray(poly, dtype=np.float64)
    if len(poly) < 2:
        return poly
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    grid = np.arange(0.0, min(s[-1], max_len) + 1e-9, step)
    return np.stack([np.interp(grid, s, poly[:, 0]), np.interp(grid, s, poly[:, 1])], 1)


def _shift_polyline(pts, d):
    """Offset a polyline sideways by d metres (d > 0 = to the right) using local normals."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 2:
        return pts
    tan = np.gradient(pts, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
    return pts + d * np.stack([-tan[:, 1], tan[:, 0]], 1)


def _mean_dy(a, b, xs, x_max=18.0):
    """Mean sideways gap (a - b) between two paths over the first metres ahead (NaN if no overlap)."""
    if a is None or b is None or len(a) < 2 or len(b) < 2:
        return np.nan
    xs = xs[xs <= x_max]
    d = bezier.resample_y(np.asarray(a), xs) - bezier.resample_y(np.asarray(b), xs)
    return float(np.nanmean(d)) if np.isfinite(d).any() else np.nan


def _moving_average(pts, k=3):
    if len(pts) <= k:
        return pts
    ker = np.ones(k) / k
    out = pts.copy()
    for d in range(2):
        out[k // 2: len(pts) - k // 2, d] = np.convolve(pts[:, d], ker, mode="valid")
    return out


class LaneEstimator:
    """mode='ego'      : ego lane (marching) + road-edge fallback (our method, SnowyLane-style)
       mode='markings' : painted lane markings only (how a conventional lane-keeping system works)"""

    def __init__(self, bev, lane_width=3.5, row_step=4, min_points=8, smooth=0.5, hold_frames=30, mode="ego",
                 step=1.0, max_steps=40, keep_right_m=0.7, mem_rate=0.03, max_lane_w=4.6):
        self.mode = mode
        self.bev = bev
        self.lane_width = lane_width
        self.row_step = row_step
        self.min_points = min_points
        self.smooth = smooth
        self.hold_frames = hold_frames
        self.step, self.max_steps = step, max_steps
        self.x_grid = np.arange(4.0, 25.01, 0.5)
        self.center = None              # smoothed lane centre, polyline (N,2) every 0.5 m
        self.edge_offset = None         # learned distance: right road edge -> lane centre
        self.lost = 0
        self._road_mid = None
        self.mem_r = None               # remembered distance: right road edge -> our lane centre (m)
        self.mem_l = None               # remembered distance: left road edge -> our lane centre (m)
        self.mem_rate = mem_rate        # how fast the memory follows (per frame; 0.03 at 20 FPS = ~1.5 s)
        self._edge_l = self._edge_r = None
        self.keep_right_m = keep_right_m  # own lane this far LEFT of the right-hand-lane estimate -> keep right
        self.max_lane_w = max_lane_w      # own lane wider than this = the AI marked the whole road (CARLA: 4.6 m)

    # -------------------------------------------------------------- helpers
    def _lookup(self, mask, pts):
        """mask value at metric points (N,2); False outside the bird's-eye view."""
        col = np.round((pts[:, 1] - self.bev.ys[0]) / self.bev.res).astype(int)
        row = np.round((self.bev.xs[0] - pts[:, 0]) / self.bev.res).astype(int)
        ok = (row >= 0) & (row < mask.shape[0]) & (col >= 0) & (col < mask.shape[1])
        out = np.zeros(len(pts), dtype=bool)
        out[ok] = mask[row[ok], col[ok]]
        return out

    def _visible(self, pts):
        return self._lookup(self.bev.visible, pts)

    def _ref_y(self):
        return float(self.center[0, 1]) if self.center is not None and len(self.center) else 0.0

    def _heading0(self):
        """Initial direction of travel: where the previous lane centre started heading (if sensible),
        otherwise straight ahead."""
        if self.center is not None and len(self.center) >= 5:
            d = self.center[4] - self.center[0]
            n = np.linalg.norm(d)
            if n > 1e-6 and d[0] / n > np.cos(np.radians(60)):
                return d / n
        return np.array([1.0, 0.0])

    # -------------------------------------------------------------- lane marching (primary)
    def _march(self, mask, half=6.0, wmin=1.2, wmax=5.5, min_start=1.5, check_visible=False):
        """Follow a mask (lane or whole road) from the car outwards. Returns (left pts, right pts, centre pts)."""
        s = np.arange(-half, half + 1e-4, self.bev.res)              # slice across the lane / road
        h = self._heading0()
        # start: the run nearest the previous lane position, in the nearest rows that contain lane
        p = None
        for x0 in np.arange(self.bev.xs[-1] + 0.5, 9.0, 0.5):
            start = np.array([x0, self._ref_y()])
            n = np.array([-h[1], h[0]])
            vals = self._lookup(mask, start + s[:, None] * n)
            runs = _runs(np.flatnonzero(vals))
            if runs:
                r = min(runs, key=lambda r: abs(0.5 * (s[r[0]] + s[r[-1]])))
                if len(r) * self.bev.res >= min_start:
                    p = start + 0.5 * (s[r[0]] + s[r[-1]]) * n
                    break
        if p is None:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2))

        left, right, mids = [], [], []
        for _ in range(self.max_steps):
            n = np.array([-h[1], h[0]])                               # right-hand normal
            vals = self._lookup(mask, p + s[:, None] * n)
            runs = _runs(np.flatnonzero(vals))
            if not runs:
                break
            r = min(runs, key=lambda r: abs(0.5 * (s[r[0]] + s[r[-1]])))
            w = (r[-1] - r[0] + 1) * self.bev.res
            if w < wmin or w > wmax:                                  # lost it, or slice runs along it
                break
            lp, rp = p + s[r[0]] * n, p + s[r[-1]] * n
            beyond = np.stack([lp - 2 * self.bev.res * n, rp + 2 * self.bev.res * n])
            if check_visible and not self._visible(beyond).all():  # edge cut off by the image border:
                p = p + self.step * h                             # its position is unknown, skip ahead
                continue
            mid = 0.5 * (lp + rp)
            left.append(lp)
            right.append(rp)
            mids.append(mid)
            if len(mids) >= 3:                                        # turn with the lane
                d = mids[-1] - mids[-3]
                if np.linalg.norm(d) > 1e-6:
                    h = 0.5 * h + 0.5 * d / np.linalg.norm(d)
                    h /= np.linalg.norm(h)
            p = mid + self.step * h
        return np.array(left), np.array(right), np.array(mids)

    def _ego_center(self, ego, out):
        L, R, M = self._march(ego)
        if len(M) < self.min_points:
            return None
        raw_w = float(np.median(np.linalg.norm(R - L, axis=1)))
        out["raw_width"] = raw_w                                      # unclipped: tells "whole road" apart
        w = float(np.clip(raw_w, 2.8, 4.2))
        mids = _moving_average(M, 3)
        center = mids
        try:                                                          # paper: Bézier edges shifted inward
            cl, cr = bezier.fit(L), bezier.fit(R)
            a, b = _resample(bezier.shift(cl, +w / 2)), _resample(bezier.shift(cr, -w / 2))
            n = min(len(a), len(b))
            if n >= 6:
                bz = 0.5 * (a[:n] + b[:n])
                ref = _resample(mids)[:n]
                m = min(len(ref), n)
                # a single cubic can't follow every road; use it only where it matches the measured middle
                if m >= 6 and np.mean(np.linalg.norm(bz[:m] - ref[:m], axis=1)) < 0.35:
                    center = bz
                out.update(left=bezier.evaluate(cl), right=bezier.evaluate(cr))
        except np.linalg.LinAlgError:
            pass
        if out.get("left") is None:
            out.update(left=L, right=R)
        out.update(source="ego lane", width=w)
        return _resample(center)

    # -------------------------------------------------------------- road edge (paper: infrastructure)
    def _edge_center(self, road):
        """Road edges from the whole road, and the centre of the RIGHT-hand lane from the right edge.

        Follows the whole road. Each edge point is kept only where that edge is really seen (not cut off by the
        image border): in a right turn the right edge is often out of view while the left one is visible.
        Sets self._edge_l / self._edge_r (visible edge points) and self._road_mid.
        Returns (centre, right edge, width); centre is None if the right edge or the width is unknown, or on wide
        multi-lane roads, where the edge cannot tell which lane is ours."""
        L, R, M = self._march(road, half=12.0, wmin=2.5, wmax=20.0, min_start=2.5)
        self._edge_l = self._edge_r = self._road_mid = None
        if len(M) < 3:
            return None, None, None
        tan = np.gradient(M, axis=0)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
        nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)                      # right-hand normal
        lv = self._visible(L - 3 * self.bev.res * nrm)
        rv = self._visible(R + 3 * self.bev.res * nrm)
        both = lv & rv
        self._edge_l = L[lv] if lv.sum() >= self.min_points else None
        self._edge_r = R[rv] if rv.sum() >= self.min_points else None
        self._road_mid = M[both] if both.sum() >= 4 else None
        if self._edge_r is None:
            return None, None, None
        if both.sum() < 4:
            return None, self._edge_r, None
        W = float(np.median(np.linalg.norm(R[both] - L[both], axis=1)))
        R = self._edge_r
        if W < 5.0:
            d = W / 2.0                    # single lane
        elif W < 9.0:
            d = W / 4.0                    # one lane each way: centre of the right-hand lane
        else:
            return None, R, W              # several lanes per direction
        raw = _resample(_shift_polyline(R, -d))
        center = raw
        try:
            ce = bezier.fit(R)
            bz = _resample(bezier.shift(ce, -d))
            n = min(len(bz), len(raw))
            if n >= 6 and np.mean(np.linalg.norm(bz[:n] - raw[:n], axis=1)) < 0.35:
                center = bz
        except np.linalg.LinAlgError:
            pass
        return center, R, W

    # -------------------------------------------------------------- row scanning (fallback + markings)
    def _boundaries(self, mask, ref_y):
        """For each sampled BEV row, the run of `mask` nearest to ref_y -> (left pts, right pts)."""
        left, right = [], []
        ys = self.bev.ys
        for i in range(mask.shape[0] - 1, -1, -self.row_step):        # near -> far
            runs = _runs(np.flatnonzero(mask[i]))
            if not runs:
                continue
            run = min(runs, key=lambda r: abs(0.5 * (ys[r[0]] + ys[r[-1]]) - ref_y))
            if len(run) < 3:
                continue
            x = self.bev.xs[i]
            left.append((x, ys[run[0]]))
            right.append((x, ys[run[-1]]))
        return np.array(left), np.array(right)

    def _grid_to_poly(self, y):
        if y is None:
            return None
        ok = np.isfinite(y)
        return np.stack([self.x_grid[ok], y[ok]], 1) if ok.sum() >= 6 else None

    def _markings(self, mark, ref_y):
        """Nearest painted marking left and right of ref_y in each sampled row."""
        left, right = [], []
        ys = self.bev.ys
        hw = self.lane_width / 2
        for i in range(mark.shape[0] - 1, -1, -self.row_step):
            centers = [0.5 * (ys[r[0]] + ys[r[-1]]) for r in _runs(np.flatnonzero(mark[i]))]
            lc = [c for c in centers if ref_y - 3.0 < c < ref_y - 0.6]
            rc = [c for c in centers if ref_y + 0.6 < c < ref_y + 3.0]
            x = self.bev.xs[i]
            if lc:
                left.append((x, max(lc)))
            if rc:
                right.append((x, min(rc)))
            # follow the lane as it curves: the search window moves with the markings found
            if lc and rc:
                ref_y = 0.5 * (max(lc) + min(rc))
            elif lc:
                ref_y = max(lc) + hw
            elif rc:
                ref_y = min(rc) - hw
        return np.array(left), np.array(right)

    def _markings_center(self, bev_cls, out):
        L, R = self._markings(bev_cls == CLS_MARK, self._ref_y())
        curves = []
        if len(L) >= self.min_points:
            cl = bezier.fit(L)
            curves.append(bezier.resample_y(bezier.shift(cl, +self.lane_width / 2), self.x_grid))
            out["left"] = bezier.evaluate(cl)
        if len(R) >= self.min_points:
            cr = bezier.fit(R)
            curves.append(bezier.resample_y(bezier.shift(cr, -self.lane_width / 2), self.x_grid))
            out["right"] = bezier.evaluate(cr)
        if not curves:
            return None
        both = np.vstack(curves)
        cnt = np.isfinite(both).sum(0)
        out["source"] = "lane markings"
        return self._grid_to_poly(np.where(cnt > 0, np.nansum(both, 0) / np.maximum(cnt, 1), np.nan))

    def _learn_edge_offset(self, road, center):
        """Remember how far the lane centre is from the right road edge (used by the fallback)."""
        _, RR = self._boundaries(road, self._ref_y())
        if len(RR) < self.min_points or center is None:
            return
        cy = bezier.resample_y(center, self.x_grid)
        ey = bezier.resample_y(bezier.evaluate(bezier.fit(RR)), self.x_grid)
        d = np.nanmedian(ey - cy) if np.isfinite(ey - cy).any() else np.nan
        if np.isfinite(d):
            self.edge_offset = d if self.edge_offset is None else 0.9 * self.edge_offset + 0.1 * d

    def _learn_edge_mem(self, lane_c, edge_c):
        """Remember how far our lane centre is from each visible road edge - only while the AI's own lane and the
        right-hand-lane estimate agree (so a drift into the other lane is never learned)."""
        if edge_c is None or abs(_mean_dy(lane_c, edge_c, self.x_grid)) > 1.0:
            return
        c = lane_c[lane_c[:, 0] < 16.0] if (lane_c[:, 0] < 16.0).sum() >= 6 else lane_c[:12]
        d0, d1 = c[2] - c[0], c[-1] - c[-3]
        turn = abs(np.degrees(np.arctan2(d1[1], d1[0]) - np.arctan2(d0[1], d0[0])))
        if turn > 12.0:
            return                                               # only learn on straight-ish road, not in bends
        a = self.mem_rate
        if self._edge_r is not None:
            d = _mean_dy(self._edge_r, lane_c, self.x_grid, x_max=15.0)
            if np.isfinite(d) and 0.8 < d < 12.0:
                self.mem_r = d if self.mem_r is None else (1 - a) * self.mem_r + a * d
        if self._edge_l is not None:
            d = _mean_dy(lane_c, self._edge_l, self.x_grid, x_max=15.0)
            if np.isfinite(d) and 0.8 < d < 20.0:
                self.mem_l = d if self.mem_l is None else (1 - a) * self.mem_l + a * d

    def _memory_center(self, right_edge=None):
        """Lane centre from the remembered distances to whichever road edges are visible now (averaged)."""
        right_edge = self._edge_r if right_edge is None else right_edge
        cands, used = [], []
        if right_edge is not None and len(right_edge) >= 6 and self.mem_r is not None:
            cands.append(_resample(_shift_polyline(_moving_average(right_edge, 5), -self.mem_r))); used.append("R")
        if self._edge_l is not None and self.mem_l is not None:
            cands.append(_resample(_shift_polyline(_moving_average(self._edge_l, 5), +self.mem_l))); used.append("L")
        if not cands:
            return None, ""
        if len(cands) == 1:
            return cands[0], used[0]
        ys = [bezier.resample_y(c, self.x_grid) for c in cands]
        Y = np.vstack(ys)
        cnt = np.isfinite(Y).sum(0)
        y = np.where(cnt > 0, np.nansum(Y, 0) / np.maximum(cnt, 1), np.nan) if cnt.any() else None
        poly = self._grid_to_poly(y) if y is not None else None
        if poly is None:                                   # e.g. sharp bend: grid by x fails -> use one of them
            return cands[0], used[0]
        return poly, "L+R"

    # -------------------------------------------------------------- main
    def update(self, class_map):
        bev_cls = self.bev.warp(class_map)
        ego = bev_cls == CLS_EGO
        road = (bev_cls == CLS_ROAD) | ego | (bev_cls == CLS_MARK)
        out = dict(bev_cls=bev_cls, source="lost", left=None, right=None, center=None, width=None)

        if self.mode == "markings":
            return self._finish(self._markings_center(bev_cls, out), out)

        out_ego = dict(out)
        lane_c = self._ego_center(ego, out_ego)                 # AI's own-lane estimate
        edge_c, edge_r, road_w = self._edge_center(road)        # right road edge -> right-hand lane
        lane_w = out_ego.get("width") or self.lane_width
        raw_w = out_ego.get("raw_width", 0.0)

        # ---- is the AI's own lane believable this frame?
        why = None
        if lane_c is not None:
            side = _mean_dy(lane_c, self._road_mid, self.x_grid) if edge_c is not None else np.nan
            jump = _mean_dy(lane_c, self.center, self.x_grid, x_max=10.0) if self.center is not None else np.nan
            if raw_w > self.max_lane_w or (road_w and road_w >= 5.0 and raw_w > 0.7 * road_w):
                why = "own lane = whole road"
            elif np.isfinite(side) and side < -lane_w / 4:
                why = "own lane on the left half"
            elif np.isfinite(jump) and jump < -1.0:              # we never change lanes on purpose
                why = "own lane jumped left"

        # ---- the lane position remembered relative to the road edges (left and/or right, whichever is seen)
        mem_c, used = self._memory_center(out_ego.get("right") if why == "own lane = whole road"
                                          and self._edge_r is None else None)
        if lane_c is not None and why is None and mem_c is not None:
            if _mean_dy(lane_c, mem_c, self.x_grid) < -self.keep_right_m:
                why = "drifting left of remembered lane"

        new = None
        if lane_c is not None and why is None:
            new = lane_c
            out.update(out_ego, source="own lane")
            if edge_c is not None and abs(_mean_dy(lane_c, edge_c, self.x_grid)) < 1.0:
                out["source"] = "own lane + road edge agree"
            self._learn_edge_mem(lane_c, edge_c)
        elif mem_c is not None:                                  # hold the remembered distance to the edges
            new = mem_c
            out.update(source=f"road edge memory ({used})", right=self._edge_r, left=self._edge_l, width=road_w)
        elif edge_c is not None:                                 # nothing remembered yet: right-hand lane guess
            new = edge_c
            out.update(source="road edge (keep right)" if why else "road edge", right=edge_r, left=None,
                       width=road_w)
        if why:
            out["why"] = why
        out["mem"] = (self.mem_l, self.mem_r)
        return self._finish(new, out)

    def _finish(self, new, out):
        """Temporal smoothing (point by point along the path), holding the last centre when lost."""
        if new is not None and len(new) >= 6:
            new = _resample(new)
            if self.center is None:
                self.center = new
            else:
                n = min(len(new), len(self.center))
                merged = new.copy()
                merged[:n] = self.smooth * self.center[:n] + (1 - self.smooth) * new[:n]
                self.center = merged
            self.lost = 0
        else:
            self.lost += 1
            if self.lost > self.hold_frames:
                self.center = None
            out["source"] = "lost (holding)" if self.center is not None else "lost"
        out["center"] = self.center
        return out
