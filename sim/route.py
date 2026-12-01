"""Navigation route, like a car's GPS: which way to go at each junction.

The car steers by camera + AI on normal roads. A camera cannot tell which way to go at a junction (and the lane
markings / edges are missing there), so - like a real car using its navigation system - it follows the planned route
from the road map through the junction, then hands back to the camera on the other side.

The route is also the scoring reference: the car must stay in the route's lane (the lane it started in, then the
lane chosen at each junction).

Coordinates: CARLA world x, y in metres. CARLA yaw grows clockwise seen from above, so a right turn INCREASES yaw.
"""
import math
import random

import numpy as np

KINDS = ("straight", "left", "right")


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def turn_kind(dyaw, straight_deg=30.0):
    """Heading change through a junction (deg, + = right) -> 'straight', 'left' or 'right'."""
    if abs(dyaw) <= straight_deg:
        return "straight"
    return "right" if dyaw > 0 else "left"


class TurnChooser:
    """Decides the turn at each junction.

    plan: 'none'                  -> no navigation (camera only); the route then goes straight where possible
          'random'                -> random choice among the possible ways (repeatable with the seed)
          'straight'/'left'/'right' -> that way whenever possible, otherwise straight, otherwise random
          'left,straight,right'   -> one instruction per junction in this order (then repeats)"""

    def __init__(self, plan="random", seed=0):
        self.plan = [p.strip().lower() for p in str(plan).split(",") if p.strip()] or ["straight"]
        self.plan = ["straight" if p == "none" else p for p in self.plan]
        for p in self.plan:
            if p not in KINDS + ("random",):
                raise ValueError(f"unknown route instruction '{p}' (use straight, left, right or random)")
        self.rng = random.Random(seed)
        self.n = 0

    def choose(self, kinds):
        """kinds: list of the possible ways at this junction. Returns the index to take."""
        want = self.plan[self.n % len(self.plan)]
        self.n += 1
        if want in kinds:
            return kinds.index(want)
        if want != "random" and "straight" in kinds:
            return kinds.index("straight")
        return self.rng.randrange(len(kinds))


class Route:
    """A route along the road map, 1 m between points, starting at `start_wp` (a CARLA waypoint)."""

    def __init__(self, start_wp, length=1500.0, chooser=None, step=1.0):
        chooser = chooser or TurnChooser()
        pts, yaw, junc, width = [], [], [], []
        self.turns = []                                     # (route index where the junction starts, kind)
        wp, d = start_wp, 0.0
        while wp is not None and d <= length:
            t = wp.transform
            pts.append((t.location.x, t.location.y))
            yaw.append(t.rotation.yaw)
            junc.append(bool(wp.is_junction))
            width.append(wp.lane_width)
            nxt = wp.next(step)
            if not nxt:
                break
            if len(nxt) > 1:                                # the road splits: a junction with several ways
                kinds = [turn_kind(self._through_yaw(o) - t.rotation.yaw) for o in nxt]
                i = chooser.choose(kinds)
                self.turns.append((len(pts), kinds[i], kinds))
                wp = nxt[i]
            else:
                wp = nxt[0]
            d += step
        self.pts = np.array(pts, dtype=np.float64)
        self.yaw = np.array(yaw, dtype=np.float64)
        self.junction = np.array(junc, dtype=bool)
        self.width = np.array(width, dtype=np.float64)
        self.step = step
        self.i = 0                                          # index of the route point nearest the car

    @staticmethod
    def _through_yaw(wp, max_dist=80.0):
        """Heading after driving through the junction along this branch."""
        d = 0.0
        while wp.is_junction and d < max_dist:
            nxt = wp.next(1.0)
            if not nxt:
                break
            wp = nxt[0]
            d += 1.0
        return wp.transform.rotation.yaw

    def __len__(self):
        return len(self.pts)

    # ------------------------------------------------------------------ progress along the route
    def update(self, x, y):
        """Move the progress index to the route point nearest the car (only forwards, small window)."""
        lo, hi = max(0, self.i - 5), min(len(self.pts), self.i + 40)
        d = np.hypot(self.pts[lo:hi, 0] - x, self.pts[lo:hi, 1] - y)
        self.i = lo + int(np.argmin(d))
        return self.i

    def finished(self, margin=15):
        return self.i >= len(self.pts) - margin

    def offset(self, x, y):
        """Signed distance (m, + = right) of the car from the route's lane centre, and the lane width."""
        i = min(self.i, len(self.pts) - 2)
        a, b = self.pts[i], self.pts[i + 1]
        seg = b - a
        n = np.linalg.norm(seg)
        if n < 1e-6:
            return 0.0, float(self.width[i])
        fwd = seg / n
        right = np.array([-fwd[1], fwd[0]])                 # CARLA (left-handed): right of forward
        return float(np.dot([x - a[0], y - a[1]], right)), float(self.width[i])

    # ------------------------------------------------------------------ junction information
    def junction_state(self, enter=10.0, leave=4.0):
        """(in_nav, dist_to_junction, dist_to_exit).

        in_nav: follow the route instead of the camera - from `enter` m before a junction until `leave` m after it.
        dist_to_junction: metres to the next junction start (inf if none ahead), dist_to_exit: metres to the end
        of the junction the car is in (0 if not in one)."""
        i = self.i
        ahead = np.flatnonzero(self.junction[i:])
        dist_j = ahead[0] * self.step if len(ahead) else math.inf
        back = max(0, i - int(round(leave / self.step)))
        recently = self.junction[back:i + 1].any()
        in_j = self.junction[i]
        dist_exit = 0.0
        if in_j:
            rest = np.flatnonzero(~self.junction[i:])
            dist_exit = rest[0] * self.step if len(rest) else 0.0
        return bool(in_j or recently or dist_j <= enter), dist_j, dist_exit

    def next_turn(self):
        """(kind, metres) of the next junction instruction ahead (or the one being driven), None if none."""
        for start, kind, _ in self.turns:
            end = start
            while end < len(self.junction) and self.junction[end]:
                end += 1
            if end >= self.i:
                return kind, max(0.0, (start - self.i) * self.step)
        return None

    # ------------------------------------------------------------------ path for the controller
    def local_path(self, x, y, yaw_deg, ahead=30.0):
        """Route points from the car up to `ahead` m, in the vehicle frame (x forward, y right) - the same
        frame as the camera's lane centre, so the same steering controller can follow it."""
        i0 = self.i
        i1 = min(len(self.pts), i0 + int(round(ahead / self.step)) + 1)
        p = self.pts[i0:i1] - [x, y]
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        fwd = p[:, 0] * c + p[:, 1] * s
        right = -p[:, 0] * s + p[:, 1] * c
        return np.stack([fwd, right], 1)
