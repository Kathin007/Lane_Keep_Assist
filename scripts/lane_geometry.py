"""
lane_geometry.py - from the network's class mask to a lane centre path in metres.

  1. The painted-line pixels are seen from above: the mask is projected onto a flat ground plane.
  2. Connected pieces of paint are assigned to the left or right line, using the previous path as a guide.
  3. The path is walked forward in small steps, always half a lane width from the nearest paint of each line. It is a
     chain of points, not a formula y(x), so it can follow a 90 degree turn or more.
     With one line missing the other one is enough. This is the one-line fallback idea from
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

    def __init__(self, fx, fy, cx, cy, width, height, height_m, pitch_deg, lateral_offset_m=0.0,
                 yaw_deg=0.0):
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.width, self.height = width, height
        self.h, self.side = height_m, lateral_offset_m
        self.sin, self.cos = math.sin(math.radians(pitch_deg)), math.cos(math.radians(pitch_deg))
        self.yaw_sin, self.yaw_cos = math.sin(math.radians(yaw_deg)), math.cos(math.radians(yaw_deg))   # + = points left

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
            x, y = t * (self.cos - b * self.sin), -t * a                     # along the camera's own direction
            return x * self.yaw_cos - y * self.yaw_sin, self.side + x * self.yaw_sin + y * self.yaw_cos

    def to_image(self, x, y):
        """(x, y) in metres -> pixels."""
        x, y = np.asarray(x, float), np.asarray(y, float) - self.side
        x, y = x * self.yaw_cos + y * self.yaw_sin, -x * self.yaw_sin + y * self.yaw_cos
        depth = x * self.cos + self.h * self.sin
        return self.cx - self.fx * y / depth, self.cy + self.fy * (self.h * self.cos - x * self.sin) / depth


@dataclass
class LanePath:
    status: str = "lost"                    # "both", "left", "right" (only that line seen), "held" or "lost"
    points: Optional[np.ndarray] = None     # lane centre, one row (x, y) every STEP_M metres, nearest first
    sides: Optional[np.ndarray] = None      # distance from each point to the left and the right line, metres

    @property
    def ok(self):
        return self.points is not None

    @property
    def heading_deg(self):
        """Direction of the lane at the nearest seen point: + = the lane points to the left."""
        if not self.ok:
            return float("nan")
        d = self.points[min(4, len(self.points) - 1)] - self.points[0]
        return math.degrees(math.atan2(d[1], d[0]))

    @property
    def offset_m(self):
        """Lane centre beside the camera, continued straight back from the seen path: + = the centre is to the left."""
        if not self.ok:
            return float("nan")
        x, y = self.points[0]
        return float(y - x * math.tan(math.radians(max(-60.0, min(60.0, self.heading_deg)))))

    def shape(self, length_m):
        """(bow, direction) of the first length_m of the path: how far it bends away from a straight line, in metres, and
        where that straight line points compared with straight ahead, in degrees, + = left. None if the path is too short."""
        p = self.points[: round(length_m / STEP_M) + 1]
        if len(p) < round(2.0 / STEP_M):
            return None
        d = p - p[0]
        c = d[-1] / max(np.hypot(*d[-1]), 1e-6)
        return float(np.abs(c[0] * d[:, 1] - c[1] * d[:, 0]).max()), math.degrees(math.atan2(c[1], c[0]))

    def room(self, distance_m, half_vehicle_m):
        """Smallest gap between the tyres and a line if the vehicle drives straight ahead for distance_m."""
        near = self.points[:, 0] <= max(distance_m, self.points[0, 0])
        y, gap = self.points[near, 1], self.sides[near]
        return float(min((gap[:, 0] + y).min(), (gap[:, 1] - y).min()) - half_vehicle_m)

    def curvature(self, window_m=3.0):
        """Sharpest bend of the seen path in 1/m, + = left. Change of direction between two neighbouring window_m/2 chords."""
        if not self.ok:
            return 0.0
        k = max(2, round(window_m / 2 / STEP_M))
        if len(self.points) < 2 * k + 1:
            return 0.0
        d = self.points[k:] - self.points[:-k]
        a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        bend = (a[k:] - a[:-k]) / (k * STEP_M)
        return float(bend[np.argmax(np.abs(bend))])


STEP_M = 0.25


def _nearest(points, p):
    """Index of the row of points closest to p, and the distance."""
    d = np.hypot(points[:, 0] - p[0], points[:, 1] - p[1])
    i = int(np.argmin(d))
    return i, float(d[i])


class LaneEstimator:
    CELL_M, SIDE_M = 0.05, 7.0              # top view: cell size, and how far it reaches to each side
    MIN_LENGTH_M = 0.7                      # shorter pieces of paint are ignored
    NEAR_M, FLARE_DEG = 2.5, 25             # one-line start of the path that may be dropped: longest, sharpest per metre
    SHORT_M = 3.0                           # a path shorter than this is checked again without using the last path

    def __init__(self, projector, lane_id, cfg):
        self.cam, self.lane_id, self.cfg = projector, lane_id, cfg
        self.half = cfg["width_m"] / 2
        self.last, self.last_t = LanePath(), None
        self.rows = round((cfg["max_range_m"] - cfg["min_range_m"]) / self.CELL_M)
        self.cols = round(2 * self.SIDE_M / self.CELL_M)
        self.warp, self.warp_size = None, None

    # ---- mask -> pieces of paint in metres ------------------------------------------------------------------------
    def _top_view(self, mask):
        """Lane pixels from above. Row = distance ahead, column = distance to the left."""
        if self.warp_size != mask.shape:
            cam = self.cam.resized(mask.shape[1], mask.shape[0])
            half = self.rows / 2                                          # far cells only: always in front of the camera
            cells = np.float32([[0, half], [self.cols, half], [self.cols, self.rows], [0, self.rows]])
            u, v = cam.to_image(self.cfg["min_range_m"] + cells[:, 1] * self.CELL_M, cells[:, 0] * self.CELL_M - self.SIDE_M)
            self.warp = cv2.getPerspectiveTransform(cells, np.float32(np.stack([u, v], 1)))
            row, col = np.mgrid[: self.rows, : self.cols]
            x, y = self.cfg["min_range_m"] + row * self.CELL_M, col * self.CELL_M - self.SIDE_M - cam.side
            self.behind = x * cam.yaw_cos + y * cam.yaw_sin < 0.3          # a turned camera does not see these cells
            self.warp_size = mask.shape
        paint = (mask == self.lane_id).astype(np.uint8)
        top = cv2.warpPerspective(paint, self.warp, (self.cols, self.rows), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        top[self.behind] = 0
        return top

    def _pieces(self, mask):
        """Middle lines of the connected pieces of paint: a list of (points, directions, not an end)."""
        top = self._top_view(mask)
        n, lab, box, _ = cv2.connectedComponentsWithStats(cv2.dilate(top, np.ones((5, 5), np.uint8)))
        dist = cv2.distanceTransform(cv2.copyMakeBorder(top, 1, 1, 1, 1, cv2.BORDER_REPLICATE), cv2.DIST_L2, 3)[1:-1, 1:-1]
        ridge = (top > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 0.01)
        r, c = np.nonzero(ridge)
        ids = lab[r, c]
        xy = np.stack([self.cfg["min_range_m"] + (r + 0.5) * self.CELL_M, (c + 0.5) * self.CELL_M - self.SIDE_M], 1)
        out = []
        for k in range(1, n):
            if math.hypot(box[k, cv2.CC_STAT_WIDTH], box[k, cv2.CC_STAT_HEIGHT]) * self.CELL_M < self.MIN_LENGTH_M:
                continue
            p = xy[ids == k]
            if len(p) >= 5:
                out.append(self._smooth(p))
        return out

    @staticmethod
    def _smooth(p):
        """Each point moved to the middle of its neighbours within half a metre, the line's unit direction there, and
        whether the line goes on to both sides of the point (False at its ends, True on a sharp corner)."""
        d = p[None] - p[:, None]
        near = (np.einsum("ijk,ijk->ij", d, d) < 0.25).astype(float)
        n = near.sum(1)
        mean = np.einsum("ij,ijk->ik", near, d) / n[:, None]
        cov = np.einsum("ij,ijk,ijl->ikl", near, d, d) / n[:, None, None] - mean[:, :, None] * mean[:, None, :]
        a = 0.5 * np.arctan2(2 * cov[:, 0, 1], cov[:, 0, 0] - cov[:, 1, 1])
        dist = np.sqrt(np.einsum("ijk,ijk->ij", d, d))
        ring = ((dist > 0.3) & (dist < 0.7)) / np.maximum(dist, 1e-6)
        one_way = np.hypot(*np.einsum("ij,ijk->ki", ring, d)) / np.maximum((ring > 0).sum(1), 1)      # 1 = all on one side
        return p + mean, np.stack([np.cos(a), np.sin(a)], 1), (one_way < 0.85) & (ring > 0).any(1)

    def _sides(self, pieces, guide):
        """Assign each piece to the left (1) or right (-1) line, judged by its end nearest to the vehicle."""
        ahead = guide[-1] - guide[max(0, len(guide) - 5)]
        ahead = ahead / max(np.hypot(*ahead), 1e-6)
        guide = np.vstack([guide, guide[-1] + ahead * np.arange(STEP_M, 3.0, STEP_M)[:, None]])
        along = np.gradient(guide, axis=0)
        sides = {1: [], -1: []}
        for p, d, inner in pieces:
            i = np.argmin(np.hypot(p[:, None, 0] - guide[None, :, 0], p[:, None, 1] - guide[None, :, 1]), 1)
            near = i <= i.min() + round(1.5 / STEP_M)
            v = p[near] - guide[i[near]]
            t = along[i[near]]
            off = float(np.median((t[:, 0] * v[:, 1] - t[:, 1] * v[:, 0]) / np.hypot(t[:, 0], t[:, 1])))
            if abs(abs(off) - self.half) < 0.8 * self.half:
                sides[1 if off > 0 else -1].append((p, d, inner))
        return {s: tuple(np.concatenate(a) for a in zip(*v)) for s, v in sides.items() if v}

    # ---- pieces -> centre path --------------------------------------------------------------------------------------
    def _walk(self, sides, start, heading):
        """Walk along the lane. Returns the centre points, their distance to both lines and which lines supported them."""
        p, h = np.array(start, float), np.array(heading, float)
        path, both, gaps, used, blind, seen = [], [], [], {1: 0, -1: 0}, 0.0, 0
        for _ in range(round(2 * self.cfg["max_range_m"] / STEP_M)):
            p = p + STEP_M * h
            found = {}
            for s, (pts, dirs, inner) in sides.items():
                i, d = _nearest(pts, p)
                if not 0.4 * self.half < d < 1.6 * self.half:
                    continue
                to = (pts[i] - p) / d
                out = np.array([-dirs[i][1], dirs[i][0]])            # at right angles to the line, away from the lane
                out = out if out @ to > 0 else -out
                if abs(to @ dirs[i]) > 0.35 or (pts[i] - out * self.half - p) @ h <= -0.5 * STEP_M:
                    if not inner[i]:                                 # not beside the line but past its end
                        continue
                    out = to                                         # a sharp corner in the paint: go round it
                along = np.array([out[1], -out[0]]) * s              # driving direction with this line on side s
                centre = pts[i] - out * self.half
                if along @ h > -0.2 and (centre - p) @ h > -0.5 * STEP_M:     # never step backwards at the end of a line
                    found[s] = (d, centre, along, pts[i], out)
            if len(found) == 2 and abs(found[1][0] + found[-1][0] - 2 * self.half) > self.cfg["width_tolerance"] * 2 * self.half:
                best = min(found, key=lambda s: abs(found[s][0] - self.half))      # wrong spacing: believe the likelier one
                found = {best: found[best]}
            if found:
                centre = np.mean([f[1] for f in found.values()], 0)
                h = h + np.mean([f[2] for f in found.values()], 0)
                h /= np.hypot(*h)
                p = p + (0.6 if path else 1.0) * (centre - p)
                for s in found:
                    used[s] += 1
                blind, seen = 0.0, len(path) + 1
            elif path:
                blind += STEP_M
                if blind > self.cfg["max_gap_m"]:
                    break
            if found or path:
                path.append(p.copy())
                both.append(len(found) == 2)
                gaps.append([abs((found[s][3] - p) @ found[s][4]) if s in found else self.half for s in (1, -1)])
        path, gaps = np.array(path[:seen]), np.array(gaps[:seen])
        # The nearest metres often show one line only. If that line flares out there more sharply than any lane we could
        # drive, it is not a bend: start the path where both lines are seen.
        k = both.index(True) if True in both else 0
        if 0 < k <= round(self.NEAR_M / STEP_M) and len(path) > k + 8 and all(both[k: k + 8]):
            d = np.diff(path[: k + 5], axis=0)
            a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
            if np.abs(a[4:] - a[:-4]).max(initial=0) > math.radians(self.FLARE_DEG):
                path, gaps, seen = path[k:], gaps[k:], seen - k
        for _ in range(2 if seen > 2 else 0):                        # take out the small steps left by the top view's cells
            path[1:-1] = (path[:-2] + 2 * path[1:-1] + path[2:]) / 4
        return path, gaps, used

    def _measure(self, mask):
        pieces = self._pieces(mask)
        if not pieces:
            return None
        ahead = np.stack([np.arange(0, 4, STEP_M), np.zeros(round(4 / STEP_M))], 1)
        path = self._follow(pieces, self.last.points if self.last.ok else ahead)
        if self.last.ok and (path is None or len(path.points) * STEP_M < self.SHORT_M):
            fresh = self._follow(pieces, ahead)                      # a wrong last path must not mislead the next frames
            if fresh is not None and (path is None or len(fresh.points) > len(path.points)):
                path = fresh
        return path

    def _follow(self, pieces, guide):
        """The path when the left and right lines are told apart with the given guide, or None."""
        path = None
        for _ in range(2):                                           # second pass: far pieces judged by the new path
            sides = self._sides(pieces, guide)
            if not sides:
                break
            pts, gaps, used = self._walk(sides, (0.0, 0.0), (1.0, 0.0))
            if len(pts) * STEP_M < 1.0 or (path is not None and len(pts) < len(path.points) / 2):
                break
            status = "both" if min(used.values()) > 0.2 * len(pts) else "left" if used[1] > used[-1] else "right"
            path = LanePath(status, pts, gaps)
            guide = pts
        return path

    # ---- one frame ------------------------------------------------------------------------------------------------
    def update(self, mask, t):
        """mask: class indices, any size. t: time of the frame in seconds."""
        new = self._measure(mask)
        if new is None or (self.last.ok and self._jump(new) > self.cfg["max_jump_m"]):     # nothing seen, or not credible
            if self.last.ok and t - self.last_t <= self.cfg["hold_s"]:
                return LanePath("held", self.last.points, self.last.sides)
            self.last, self.last_t = LanePath(), None
            return self.last
        self.last, self.last_t = new, t
        return new

    def _jump(self, new):
        """Typical sideways change of the path since the last good frame, over the first metres."""
        old, p = self.last.points, new.points[: round(4.0 / STEP_M)]
        d = np.array([_nearest(old, q)[1] for q in p])
        d = d[: max(1, min(len(d), len(old)))]
        return float(np.median(d))
