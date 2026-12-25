"""
lane_geometry.py - from the network's class mask to a lane centre path in metres.

  1. Every painted-line pixel run in the mask is projected onto a flat ground plane (GroundProjector).
  2. Connected pieces of paint are assigned to the left or right line, using the previous path as a guide.
  3. Each line is shifted sideways by half a lane width, so both describe the lane centre, and one curve is fitted.
     With one line missing the other one still gives the centre. This is the one-line fallback idea from
     https://github.com/tsiggi/LaneAssist (Christos-Alexandros Tsingiropoulos, "VROOM - BFMC 2023 Competition
     Project"), written here in metres instead of fixed pixel shifts. No code was copied.
  4. If nothing usable is seen, or the path jumps further than a vehicle can move, the last path is held for hold_s
     and then the lane is reported as lost. The next good frame starts afresh.

Ground coordinates: x = metres ahead of the camera, y = metres to the LEFT of the vehicle centre line.
"""
import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


class GroundProjector:
    """Pinhole camera above flat ground. fx, fy, cx, cy belong to an image of the given width and height."""

    def __init__(self, fx, fy, cx, cy, width, height, height_m, pitch_deg, lateral_offset_m=0.0):
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.width, self.height = width, height
        self.h, self.side = height_m, lateral_offset_m
        self.sin, self.cos = math.sin(math.radians(pitch_deg)), math.cos(math.radians(pitch_deg))

    @classmethod
    def from_fov(cls, hfov_deg, width, height, **mount):
        f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
        return cls(f, f, width / 2, height / 2, width, height, **mount)

    def resized(self, width, height):
        """The same camera for a resized picture (the network input has another size and aspect ratio)."""
        sx, sy = width / self.width, height / self.height
        out = object.__new__(GroundProjector)
        out.__dict__.update(self.__dict__, fx=self.fx * sx, fy=self.fy * sy, cx=self.cx * sx, cy=self.cy * sy,
                            width=width, height=height)
        return out

    def to_ground(self, u, v):
        """Pixels -> (x, y) in metres. Points at or above the horizon become infinite."""
        a, b = (np.asarray(u, float) - self.cx) / self.fx, (np.asarray(v, float) - self.cy) / self.fy
        down = self.sin + b * self.cos
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(down > 1e-6, self.h / down, np.inf)
            return t * (self.cos - b * self.sin), self.side - t * a

    def to_image(self, x, y):
        """(x, y) in metres -> pixels."""
        x, y = np.asarray(x, float), np.asarray(y, float) - self.side
        depth = x * self.cos + self.h * self.sin
        return self.cx - self.fx * y / depth, self.cy + self.fy * (self.h * self.cos - x * self.sin) / depth


@dataclass
class LanePath:
    status: str = "lost"                    # "both", "left", "right" (only that line seen), "held" or "lost"
    coef: Optional[np.ndarray] = None       # y = coef[0] x^2 + coef[1] x + coef[2]
    x_min: float = 0.0                      # range the paint actually covered
    x_max: float = 0.0

    @property
    def ok(self):
        return self.coef is not None

    @property
    def offset_m(self):
        """Lane centre relative to the camera position: + = the lane centre is to the left."""
        return float(self.coef[2]) if self.ok else float("nan")

    @property
    def heading_deg(self):
        return math.degrees(math.atan(self.coef[1])) if self.ok else float("nan")


def _fit(x, y):
    """Curve through the points, every half metre of road counting the same (near paint has far more pixels)."""
    _, inv, cnt = np.unique(np.floor(x / 0.5), return_inverse=True, return_counts=True)
    w = np.sqrt(1.0 / cnt[inv])
    span = x.max() - x.min()
    deg = 2 if span >= 4.0 else 1
    coef = np.polyfit(x, y, deg, w=w)
    return np.r_[np.zeros(2 - deg), coef]


class LaneEstimator:
    MIN_POINTS, MIN_SPAN_M, NEAR_M = 6, 1.0, 2.0

    def __init__(self, projector, lane_id, cfg):
        self.cam, self.lane_id, self.cfg = projector, lane_id, cfg
        self.half = cfg["width_m"] / 2
        self.last, self.last_t = LanePath(), None

    # ---- mask -> pieces of paint in metres ------------------------------------------------------------------------
    def _pieces(self, mask):
        h, w = mask.shape
        cam = self.cam.resized(w, h)
        n, lab = cv2.connectedComponents((mask == self.lane_id).astype(np.uint8), connectivity=8)
        pts = [[] for _ in range(n)]
        for v in range(0, h, 2):
            row = lab[v]
            edge = np.flatnonzero(np.diff(row)) + 1
            for s, e in zip(np.r_[0, edge], np.r_[edge, w]):
                if row[s]:
                    pts[row[s]].append(((s + e - 1) / 2, v))
        out = []
        for p in pts:
            if len(p) < self.MIN_POINTS:
                continue
            u, v = np.array(p, float).T
            x, y = cam.to_ground(u, v)
            keep = (x >= self.cfg["min_range_m"]) & (x <= self.cfg["max_range_m"])
            x, y = x[keep], y[keep]
            if len(x) >= self.MIN_POINTS and x.max() - x.min() >= self.MIN_SPAN_M:
                out.append((x, y))
        return out

    def _sides(self, pieces):
        """Assign each piece to the line it lies closest to, judged by its near end."""
        guide = self.last.coef if self.last.ok else np.zeros(3)
        sides = {1: [], -1: []}
        for x, y in pieces:
            near = x <= x.min() + self.NEAR_M
            d = float(np.median(y[near] - np.polyval(guide, x[near])))
            side = 1 if d > 0 else -1
            if abs(abs(d) - self.half) < 0.8 * self.half:
                sides[side].append((x, y))
        return {s: tuple(np.concatenate(a) for a in zip(*p)) for s, p in sides.items() if p}

    def _to_centre(self, side, x, y):
        """Shift a line by half a lane at right angles to its own direction."""
        c = _fit(x, y)
        slope = 2 * c[0] * x + c[1]
        n = np.sqrt(1 + slope ** 2)
        return x + side * self.half * slope / n, y - side * self.half / n

    # ---- one frame ------------------------------------------------------------------------------------------------
    def update(self, mask, t):
        """mask: class indices, any size. t: time of the frame in seconds."""
        new = self._measure(mask)
        if new is None or (self.last.ok and self._jump(new) > self.cfg["max_jump_m"]):     # nothing seen, or not credible
            if self.last.ok and self.last_t is not None and t - self.last_t <= self.cfg["hold_s"]:
                return LanePath("held", self.last.coef, self.last.x_min, self.last.x_max)
            self.last, self.last_t = LanePath(), None
            return self.last
        if self.last.ok:
            a = self.cfg["smoothing"]
            new.coef = a * new.coef + (1 - a) * self.last.coef
        self.last, self.last_t = new, t
        return new

    def _jump(self, new):
        """Largest sideways change of the path since the last good frame, over the distance we steer on."""
        x = np.linspace(2.0, 6.0, 5)
        return float(np.abs(np.polyval(new.coef, x) - np.polyval(self.last.coef, x)).max())

    def _measure(self, mask):
        sides = self._sides(self._pieces(mask))
        if not sides:
            return None
        centre = {s: self._to_centre(s, *p) for s, p in sides.items()}
        if len(centre) == 2 and not self._plausible(centre):
            ref = self.last.coef if self.last.ok else np.zeros(3)     # keep the line that fits the previous path
            err = {s: np.median(np.abs(y - np.polyval(ref, x))) for s, (x, y) in centre.items()}
            centre = {s: centre[s] for s in [min(err, key=err.get)]}
        x, y = (np.concatenate(a) for a in zip(*centre.values()))
        status = "both" if len(centre) == 2 else "left" if 1 in centre else "right"
        return LanePath(status, _fit(x, y), float(x.min()), float(x.max()))

    def _plausible(self, centre):
        """Both lines must point at about the same centre, which means they are about one lane width apart."""
        (xl, yl), (xr, yr) = centre[1], centre[-1]
        lo, hi = max(xl.min(), xr.min()), min(xl.max(), xr.max())
        if hi <= lo:
            lo = hi = (lo + hi) / 2
        grid = np.linspace(lo, hi, 5)
        gap = np.polyval(_fit(xl, yl), grid) - np.polyval(_fit(xr, yr), grid)
        return float(np.abs(gap).max()) < self.cfg["width_tolerance"] * self.cfg["width_m"]
