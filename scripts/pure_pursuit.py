"""
pure_pursuit.py - adaptive pure pursuit: steering angle from the lane path, the wheelbase and the speed.

The rear axle is steered along a circle through one point on the path, look-ahead distance Ld away:

    wheel angle = atan( 2 * wheelbase * y / Ld^2 )       y = sideways distance to that point

A long Ld is calm at speed but cuts corners, because the vehicle heads for a point that is already round the bend.
On a bend of radius R it cuts by about Ld^2 / (8 R). R is measured on the path the camera sees, so:

    straight or gentle   Ld = lookahead_time_s * speed + wheelbase
    it would cut more    Ld = sqrt(8 * R * corner_cut_m)          -> "turn" is True
    than corner_cut_m

The camera does not see the bend right beside the vehicle, so the bend the wheels are steering counts as well.
Ld shrinks at once when a turn comes into view and grows back slowly.

The point must also lie at least beyond_paint_m past the first paint the camera sees. The start of the path only tells
how far the vehicle is from the centre, not where the lane goes: aiming there steers the wrong way at the start of a bend.
Straight lane: exactly 0 degrees is commanded, instead of small corrections left and right, while all of this is true:
the path ahead does not bend, it runs parallel to straight ahead, and driving straight ahead keeps the tyres room_m away
from both lines. As soon as one of them fails, pure pursuit steers again.
Sign of the result: + = steer RIGHT (the team's convention). It is the angle at the road wheels, in degrees.
"""
import math

import numpy as np


class PurePursuit:
    GROW_MPS = 2.0                                            # how fast Ld grows back after a turn, metres per second

    def __init__(self, vehicle, pursuit, camera_ahead_m, straight=None):
        self.wheelbase = vehicle["wheelbase_m"]
        self.max_deg, self.max_rate = vehicle["max_wheel_deg"], vehicle["max_wheel_rate_dps"]
        self.cfg, self.ahead = pursuit, camera_ahead_m
        self.angle, self.want, self.t = 0.0, 0.0, None
        self.ld, self.turn = None, False
        self.curve = 0.0                                      # sharpest bend in view, 1/m, + = left
        self.straight, self.centred, self.since = straight, False, None
        self.half_vehicle = (vehicle["track_m"] + vehicle.get("tyre_width_m", 0.0)) / 2
        self.target = None                                    # (x, y) from the camera, for drawing

    def lookahead(self, speed_mps, curve, speed_known):
        """(look-ahead distance, True if it was shortened for a turn)"""
        c, k = self.cfg, max(abs(curve), 1e-6)
        normal = max(c["min_lookahead_m"], c["lookahead_time_s"] * speed_mps + self.wheelbase)
        no_cut = math.sqrt(8 * c["corner_cut_m"] / k)
        if no_cut >= normal:
            return normal, False
        if not speed_known:                                   # the driver has to slow down for this turn anyway
            speed_mps = min(speed_mps, math.sqrt(c["turn_accel_mps2"] / k))
        floor = max(c["min_lookahead_m"], c["floor_time_s"] * speed_mps + c["floor_gain"] * speed_mps ** 2 + self.wheelbase)
        return min(normal, max(no_cut, floor)), True

    def update(self, path, speed_mps, t, speed_known=False):
        """Next wheel angle. A lost lane returns the wheels to straight, at the same limited rate."""
        dt = max(0.0, t - self.t) if self.t is not None else 0.0
        self.t = t
        if path.ok:
            a = self.cfg["smoothing"]
            wanted = self._wanted(path, speed_mps, speed_known, dt)
            self.centred = self._keep_straight(path, wanted, t)
            self.want = 0.0 if self.centred else a * wanted + (1 - a) * self.want
        else:
            self.centred, self.since = False, None
            self.want, self.target, self.ld, self.turn, self.curve = 0.0, None, None, False, 0.0
        step = self.max_rate * dt
        self.angle += min(max(self.want - self.angle, -step), step)
        return self.angle

    def _keep_straight(self, path, wanted, t):
        """True while the wheels should stay straight. Leaving needs a clearer sign than entering, so it does not flicker,
        and a correction that has started is finished (wanted angle below enter_deg) before the wheels go straight again."""
        c = self.straight
        shape = path.shape(c["length_m"]) if c else None
        if shape is None:                                     # not enough lane in view to call it straight
            self.since = None
            return False
        bow, direction = shape[0], abs(shape[1])
        room = path.room(c["ahead_m"], self.half_vehicle)
        if self.centred:
            if room < c["room_m"] - c["room_hysteresis_m"]:   # the vehicle has drifted: correct at once
                return False
            if (bow < c["leave_bow_m"] and direction < c["leave_direction_deg"]
                    and abs(wanted) < c.get("leave_deg", math.inf)):
                self.since = None
                return True
            self.since = self.since if self.since is not None else t
            return t - self.since < c["leave_s"]              # one odd frame does not end it, a bend that stays does
        if room < c["room_m"] or bow > c["bow_m"] or direction > c["direction_deg"] or abs(wanted) > c["enter_deg"]:
            self.since = None
            return False
        self.since = self.since if self.since is not None else t
        if t - self.since < c["enter_s"]:
            return False
        self.since = None
        return True

    def _wanted(self, path, speed_mps, speed_known, dt):
        self.curve = path.curvature()
        own = -math.tan(math.radians(self.angle)) / self.wheelbase      # still turning: the bend beside us is out of view
        if abs(own) > abs(self.curve):
            self.curve = own
        ld, self.turn = self.lookahead(speed_mps, self.curve, speed_known)
        first = math.hypot(path.points[0, 0] + self.ahead, path.points[0, 1])
        ld = max(ld, first + self.cfg["beyond_paint_m"])
        self.ld = ld if self.ld is None else max(min(ld, self.ld + self.GROW_MPS * dt), first + self.cfg["beyond_paint_m"])
        p = path.points
        end = p[-1] - p[-min(5, len(p))]                      # at most 1.5 m past the seen paint
        end = end / max(np.hypot(*end), 1e-6)
        p = np.vstack([p, p[-1] + end * np.arange(0.25, 1.51, 0.25)[:, None]])
        far = np.hypot(p[:, 0] + self.ahead, p[:, 1])
        hit = np.flatnonzero(far >= self.ld)
        i = int(hit[0]) if hit.size else len(p) - 1
        x, y, d = p[i, 0], p[i, 1], far[i]
        if 0 < i and hit.size:                                # exact point between two path points
            f = (self.ld - far[i - 1]) / max(far[i] - far[i - 1], 1e-6)
            x, y = p[i - 1] + f * (p[i] - p[i - 1])
            d = math.hypot(x + self.ahead, y)
        self.target = (float(x), float(y))
        deg = -math.degrees(math.atan2(2 * self.wheelbase * y, d ** 2))
        return min(max(deg, -self.max_deg), self.max_deg)
