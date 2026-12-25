"""
pure_pursuit.py - steering angle from the lane path, the wheelbase and the speed.

The rear axle is steered along a circle through one point on the path, look-ahead distance Ld away:

    wheel angle = atan( 2 * wheelbase * y / Ld^2 )       y = sideways distance to that point

Ld grows with speed, which keeps the steering calm when the vehicle is fast.
Sign of the result: + = steer RIGHT (the team's convention). It is the angle at the road wheels, in degrees.
"""
import math

import numpy as np


class PurePursuit:
    def __init__(self, vehicle, pursuit, camera_ahead_m):
        self.wheelbase = vehicle["wheelbase_m"]
        self.max_deg, self.max_rate = vehicle["max_wheel_deg"], vehicle["max_wheel_rate_dps"]
        self.time, self.min_ld = pursuit["lookahead_time_s"], pursuit["min_lookahead_m"]
        self.ahead = camera_ahead_m
        self.angle, self.t = 0.0, None
        self.target = None                                    # (x, y) from the camera, for drawing

    def lookahead(self, speed_mps):
        return max(self.min_ld, self.time * speed_mps + self.wheelbase)

    def update(self, path, speed_mps, t):
        """Next wheel angle. A lost lane returns the wheels to straight, at the same limited rate."""
        want = self._wanted(path, speed_mps) if path.ok else 0.0
        if not path.ok:
            self.target = None
        step = self.max_rate * max(0.0, t - self.t) if self.t is not None else 0.0
        self.t = t
        self.angle += min(max(want - self.angle, -step), step)
        return self.angle

    def _wanted(self, path, speed_mps):
        ld = self.lookahead(speed_mps)
        x = np.arange(max(0.0, 0.2 - self.ahead), max(path.x_max, 0.5) + 2.0, 0.05)   # at most 2 m past the seen paint
        y = np.polyval(path.coef, x)
        far = np.hypot(x + self.ahead, y)
        hit = np.flatnonzero(far >= ld)
        i = int(hit[0]) if hit.size else len(x) - 1
        self.target = (float(x[i]), float(y[i]))
        deg = -math.degrees(math.atan2(2 * self.wheelbase * y[i], far[i] ** 2))
        return min(max(deg, -self.max_deg), self.max_deg)
