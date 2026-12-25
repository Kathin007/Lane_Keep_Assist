"""Run with:  python -m pytest tests      (no camera, no trained model and no vehicle needed)"""
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from lane_geometry import GroundProjector, LaneEstimator, LanePath  # noqa: E402
from pure_pursuit import PurePursuit  # noqa: E402
from steering_link import SteeringLink  # noqa: E402

CFG = yaml.safe_load((ROOT / "config" / "vehicle.yaml").read_text(encoding="utf-8"))
CAM, VEH, LANE = CFG["camera"], CFG["vehicle"], CFG["lane"]
HALF = LANE["width_m"] / 2
PROJ = GroundProjector.from_fov(78, 1280, 720, height_m=CAM["height_m"], pitch_deg=CAM["pitch_deg"])


def track(radius, turns=(10, 20)):
    """Straight, then right/left turn pairs, then straight. Rows of x, y, heading (left positive)."""
    seg = [(15, 0)]
    for a in turns:
        s = radius * math.radians(a)
        seg += [(s, -1 / radius), (s, 1 / radius), (6, 0)]
    seg += [(30, 0)]
    x = y = h = 0.0
    out = []
    for length, k in seg:
        for _ in range(round(length / 0.05)):
            out.append((x, y, h))
            x, y, h = x + 0.05 * math.cos(h), y + 0.05 * math.sin(h), h + 0.05 * k
    return np.array(out)


def render(trk, x, y, h, sides=(1, -1)):
    """The mask a perfect network would give for a camera at x, y with heading h."""
    cam, mask = PROJ.resized(480, 288), np.zeros((288, 480), np.uint8)
    for s in sides:
        quads = []
        for edge in (HALF - 0.05, HALF + 0.05):
            px, py = trk[:, 0] - s * edge * np.sin(trk[:, 2]) - x, trk[:, 1] + s * edge * np.cos(trk[:, 2]) - y
            fx, fy = px * math.cos(h) + py * math.sin(h), -px * math.sin(h) + py * math.cos(h)
            quads.append((fx, fy))
        ok = (quads[0][0] > 0.7) & (quads[0][0] < 25) & (np.hypot(trk[:, 0] - x, trk[:, 1] - y) < 26)
        idx = np.flatnonzero(ok)
        if idx.size:
            a, b = (np.stack(cam.to_image(q[0][idx], q[1][idx]), 1) for q in quads)
            cv2.fillPoly(mask, [np.clip(np.vstack([a, b[::-1]]), -5000, 5000).round().astype(np.int32)], 2)
    return mask


STRAIGHT = np.stack([np.arange(0, 60, 0.05), np.zeros(1200), np.zeros(1200)], 1)


def estimator():
    return LaneEstimator(PROJ, 2, LANE)


def test_projection_round_trip():
    x, y = np.array([2.0, 5.0, 12.0]), np.array([1.75, -0.4, -1.75])
    bx, by = PROJ.to_ground(*PROJ.to_image(x, y))
    assert np.allclose(bx, x) and np.allclose(by, y)


@pytest.mark.parametrize("sides,status", [((1, -1), "both"), ((1,), "left"), ((-1,), "right")])
@pytest.mark.parametrize("off", [-0.6, 0.0, 0.6])
def test_offset_in_metres_with_two_or_one_line(sides, status, off):
    path = estimator().update(render(STRAIGHT, 5, off, 0, sides), 0.0)
    assert path.status == status
    assert path.offset_m == pytest.approx(-off, abs=0.06)
    assert path.heading_deg == pytest.approx(0, abs=1.5)


def test_position_does_not_jump_when_a_line_disappears():
    est, trk = estimator(), track(25)
    a = est.update(render(trk, 14, 0.2, 0), 0.0)
    b = est.update(render(trk, 14, 0.2, 0, (1,)), 0.03)
    assert abs(a.offset_m - b.offset_m) < 0.10


def test_no_paint_is_held_and_then_lost():
    est, empty = estimator(), np.zeros((288, 480), np.uint8)
    est.update(render(STRAIGHT, 5, 0.3, 0), 0.0)
    assert est.update(empty, 0.1).status == "held"
    assert est.update(empty, 0.5).status == "lost"


def test_a_sudden_jump_is_not_believed():
    est = estimator()
    good = est.update(render(STRAIGHT, 5, 0, 0), 0.0)
    jumped = est.update(render(STRAIGHT, 5, 0.9, 0), 0.05)
    assert jumped.status == "held" and jumped.offset_m == good.offset_m


def test_lines_with_wrong_spacing_are_not_averaged():
    wide = np.array(STRAIGHT)
    mask = render(wide, 5, 0, 0, (1,))
    mask |= render(wide, 5, 1.3, 0, (-1,))                 # right line 1.3 m too far out
    assert estimator().update(mask, 0.0).status in ("left", "right")


def pursuit(rate=1e6):
    return PurePursuit(dict(VEH, max_wheel_rate_dps=rate), CFG["pursuit"], CAM["ahead_of_rear_axle_m"])


def steer(coef, speed=5.0):
    p = pursuit()
    p.update(LanePath(), speed, 0.0)
    return p.update(LanePath("both", np.array(coef, float), 1.0, 12.0), speed, 1.0)


def test_steers_towards_the_lane_centre():
    assert steer([0, 0, 0]) == pytest.approx(0)
    assert steer([0, 0, -0.5]) > 1                         # lane centre on the right: steer right (+)
    assert steer([0, 0, 0.5]) < -1


def test_faster_means_gentler():
    assert abs(steer([0, 0, -0.5], 8.0)) < abs(steer([0, 0, -0.5], 3.0))


def test_angle_and_rate_limits():
    assert steer([0, 0, -30]) <= VEH["max_wheel_deg"]
    p = pursuit(rate=15)
    p.update(LanePath(), 5, 0.0)
    assert p.update(LanePath("both", np.array([0, 0, -3.0]), 1, 12), 5, 0.1) == pytest.approx(1.5)


class FakePort:
    def __init__(self, fail=False):
        self.sent, self.fail, self.closed = [], fail, False

    def write(self, b):
        if self.fail:
            raise OSError("unplugged")
        self.sent.append(b)

    def close(self):
        self.closed = True


def test_link_repeats_a_constant_angle_then_straightens():
    port = FakePort()
    link = SteeringLink(port, 2.0, dict(send_hz=50, stale_s=0.2), max_rate_dps=100)
    link.set(3.0)
    time.sleep(0.15)
    assert port.sent.count(b"S:6.00\n") >= 4
    time.sleep(0.5)
    assert port.sent[-1] in (b"S:0.00\n", b"S:-0.00\n")
    link.close()
    assert port.closed


def test_link_failure_is_reported():
    link = SteeringLink(FakePort(fail=True), 1.0, dict(send_hz=50, stale_s=0.2), max_rate_dps=100)
    time.sleep(0.05)
    with pytest.raises(RuntimeError):
        link.set(1.0)


def drive(trk, kmh, visible=lambda s: (1, -1), delay=0.10, lag=0.08, start=0.0, assumed_kmh=None):
    """Closed loop: rendered mask -> path -> pure pursuit -> bicycle model without tyre slip. Returns front axle errors."""
    v, dt, base = kmh / 3.6, 0.02, VEH["wheelbase_m"]
    est, ctl = estimator(), PurePursuit(VEH, CFG["pursuit"], CAM["ahead_of_rear_axle_m"])
    x, y, h, wheel, cmd, errors = 2.0, start, 0.0, 0.0, 0.0, []
    queue = [0.0] * round(delay / dt)
    k = 0
    while x < trk[-1, 0] - 15:
        fx, fy = x + base * math.cos(h), y + base * math.sin(h)
        if k % 3 == 0:                                     # about 17 frames per second
            path = est.update(render(trk, fx, fy, h, visible(fx)), k * dt)
            cmd = ctl.update(path, (assumed_kmh or kmh) / 3.6, k * dt)
        queue.append(cmd)
        wheel += (queue.pop(0) - wheel) * dt / lag
        h -= v / base * math.tan(math.radians(wheel)) * dt
        x, y, k = x + v * math.cos(h) * dt, y + v * math.sin(h) * dt, k + 1
        fx, fy = x + base * math.cos(h), y + base * math.sin(h)
        i = np.argmin((trk[:, 0] - fx) ** 2 + (trk[:, 1] - fy) ** 2)
        errors.append(-(fx - trk[i, 0]) * math.sin(trk[i, 2]) + (fy - trk[i, 1]) * math.cos(trk[i, 2]))
        if abs(errors[-1]) > HALF:
            break
    return np.array(errors)


@pytest.mark.parametrize("kmh", [10, 20, 30])
def test_stays_in_lane_on_the_rulebook_turns(kmh):
    e = drive(track(25), kmh)
    assert np.abs(e).max() < 0.35 and np.abs(e[-20:]).max() < 0.10


@pytest.mark.parametrize("kmh", [10, 30])
@pytest.mark.parametrize("side", [1, -1])
def test_stays_in_lane_with_one_line_from_the_first_turn_on(kmh, side):
    e = drive(track(25), kmh, visible=lambda x: (side,) if x > 15 else (1, -1))
    assert np.abs(e).max() < 0.40 and np.abs(e[-20:]).max() < 0.10


def test_recovers_from_a_bad_start():
    e = drive(track(25), 30, start=0.5)
    assert np.abs(e[-20:]).max() < 0.10


def test_slow_driving_is_fine_when_the_assumed_speed_is_the_maximum():
    e = drive(track(25), 10, assumed_kmh=VEH["assumed_speed_kmh"])
    assert np.abs(e).max() < 0.35 and np.abs(e[-20:]).max() < 0.10


def test_copes_with_the_slowest_steering_the_rulebook_allows():
    e = drive(track(25), 30, delay=0.20)
    assert np.abs(e).max() < 0.35 and np.abs(e[-20:]).max() < 0.10
