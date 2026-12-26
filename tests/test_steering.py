"""Run with:  python -m pytest tests      (no camera, no trained model and no vehicle needed)"""
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE if (HERE / "pure_pursuit.py").exists() else HERE.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
from lane_geometry import GroundProjector, LaneEstimator, LanePath  # noqa: E402
from pure_pursuit import PurePursuit  # noqa: E402
from steering_link import SteeringLink  # noqa: E402

CFG = yaml.safe_load((SCRIPTS / "vehicle.yaml").read_text(encoding="utf-8"))
CAM, VEH, LANE = CFG["camera"], CFG["vehicle"], CFG["lane"]
HALF = LANE["width_m"] / 2
PROJ = GroundProjector.from_fov(78, 1280, 720, height_m=CAM["height_m"], pitch_deg=CAM["pitch_deg"])


def track(radius, turns=(10, -10, 20, -20), gap=6, lead=15):
    """Straight, the turns in degrees (+ = right) with a straight between each pair, straight. Rows of x, y, heading."""
    seg = [(lead, 0)]
    for i, a in enumerate(turns):
        seg.append((radius * math.radians(abs(a)), -math.copysign(1 / radius, a)))
        if i % 2:
            seg.append((gap, 0))
    seg += [(30, 0)]
    x = y = h = 0.0
    out = []
    for length, k in seg:
        for _ in range(round(length / 0.05)):
            out.append((x, y, h))
            x, y, h = x + 0.05 * math.cos(h), y + 0.05 * math.sin(h), h + 0.05 * k
    return np.array(out)


def render(trk, x, y, h, sides=(1, -1), proj=PROJ):
    """The mask a perfect network would give for a camera at x, y with heading h."""
    cam, mask = proj.resized(480, 288), np.zeros((288, 480), np.uint8)
    t = trk[np.hypot(trk[:, 0] - x, trk[:, 1] - y) < 20][::4]
    for s in sides:
        edges = []
        for edge in (HALF - 0.05, HALF + 0.05):
            px, py = t[:, 0] - s * edge * np.sin(t[:, 2]) - x, t[:, 1] + s * edge * np.cos(t[:, 2]) - y
            fx, fy = px * math.cos(h) + py * math.sin(h), -px * math.sin(h) + py * math.cos(h)
            u, v = cam.to_image(np.maximum(fx, 0.3), fy)
            edges.append((fx, np.clip(np.stack([u, v], 1), -5000, 5000).round().astype(np.int32)))
        ok = edges[0][0] > 0.3
        for i in np.flatnonzero(ok[:-1] & ok[1:]):
            if abs(t[i + 1, :2] - t[i, :2]).max() < 0.5:
                cv2.fillConvexPoly(mask, np.array([edges[0][1][i], edges[0][1][i + 1], edges[1][1][i + 1], edges[1][1][i]]), 2)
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
    assert path.offset_m == pytest.approx(-off, abs=0.08)
    assert path.heading_deg == pytest.approx(0, abs=2)


@pytest.mark.parametrize("yaw", [-8, 8])
def test_a_camera_that_points_sideways_is_corrected(yaw):
    turned = GroundProjector.from_fov(78, 1280, 720, height_m=1.2, pitch_deg=10, yaw_deg=yaw)
    x, y = turned.to_ground(*turned.to_image([3.0, 8.0], [1.0, -1.0]))
    assert np.allclose(x, [3, 8]) and np.allclose(y, [1, -1])
    path = LaneEstimator(turned, 2, LANE).update(render(STRAIGHT, 5, 0.3, 0, proj=turned), 0.0)
    assert path.offset_m == pytest.approx(-0.3, abs=0.08) and path.heading_deg == pytest.approx(0, abs=2)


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


@pytest.mark.parametrize("side", [1, -1])
def test_a_line_that_flares_out_near_the_camera_is_not_a_bend(side):
    """As in the first seconds of college_lane: one line is seen nearer than the other and turns away from the lane there."""
    x = np.arange(3.2, 9, 0.05)
    flare = np.arange(0, 1.0, 0.05)
    near = np.stack([3.2 - 0.6 * flare, side * -(1.75 + flare)], 1)[::-1]
    mask = np.zeros((288, 480), np.uint8)
    for line in (np.vstack([near, np.stack([x, 0 * x - side * 1.75], 1)]), np.stack([x, 0 * x + side * 1.75], 1)):
        u, v = PROJ.resized(480, 288).to_image(*line.T)
        cv2.polylines(mask, [np.stack([u, v], 1).round().astype(np.int32)], False, 2, 3)
    path = estimator().update(mask, 0.0)
    assert path.status == "both" and np.abs(path.points[:, 1]).max() < 0.25 and abs(path.curvature()) < 0.1


def test_a_wrong_last_path_does_not_mislead_the_next_frame():
    """As at 16 s in college_lane: the last path pointed across the right line, which was then taken for the left one."""
    est, trk = estimator(), track(4, (-90,), lead=6)
    mask = render(trk, 3, 0, 0)
    right = est.update(mask, 0.0)
    est.last = LanePath("left", np.stack([np.arange(2, 3.5, 0.25), -0.8 * np.arange(0, 1.5, 0.25)], 1))
    again = est._measure(mask)
    assert len(again.points) > 0.8 * len(right.points) and again.status == "both"


@pytest.mark.parametrize("side", [1, -1])
def test_goes_round_a_sharp_corner_in_the_paint(side):
    """Only the inner line is seen and it has a corner of 90 degrees, 4 m ahead."""
    s = np.arange(1, 4, 0.05)
    line = np.vstack([np.stack([s, 0 * s + 1.75 * side], 1), np.stack([0 * s + 4, (0.75 + s) * side], 1)])
    mask = np.zeros((288, 480), np.uint8)
    u, v = PROJ.resized(480, 288).to_image(*line.T)
    cv2.polylines(mask, [np.stack([u, v], 1).round().astype(np.int32)], False, 2, 4)
    end = estimator().update(mask, 0.0).points[-1]
    assert end[0] > 5 and side * end[1] > 1.5


def pursuit(rate=1e6):
    return PurePursuit(dict(VEH, max_wheel_rate_dps=rate), CFG["pursuit"], CAM["ahead_of_rear_axle_m"])


def straight_path(y):
    return LanePath("both", np.stack([np.arange(1, 9, 0.25), np.full(32, float(y))], 1))


def steer(y, speed=5.0):
    p = pursuit()
    p.update(LanePath(), speed, 0.0)
    return p.update(straight_path(y), speed, 1.0)


def test_steers_towards_the_lane_centre():
    assert steer(0) == pytest.approx(0)
    assert steer(-0.5) > 1                         # lane centre on the right: steer right (+)
    assert steer(0.5) < -1


def test_faster_means_gentler():
    assert abs(steer(-0.5, 8.0)) < abs(steer(-0.5, 3.0))


def test_angle_and_rate_limits():
    assert steer(-30) <= VEH["max_wheel_deg"]
    p = pursuit(rate=15)
    p.update(LanePath(), 5, 0.0)
    assert p.update(straight_path(-3.0), 5, 0.1) == pytest.approx(1.5)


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


def arc_path(radius):
    a = np.arange(0, 8 / radius, 0.25 / radius)
    return LanePath("both", np.stack([1 + radius * np.sin(a), radius * (np.cos(a) - 1)], 1))


def test_turn_sharpness_is_measured_from_the_lines():
    trk = track(5, (90,), lead=8)
    path = estimator().update(render(trk, 5, 0, 0), 0.0)
    assert path.curvature() == pytest.approx(-1 / 5, rel=0.25)
    assert abs(estimator().update(render(STRAIGHT, 5, 0, 0), 0.0).curvature()) < 0.02


def test_lookahead_shrinks_only_in_a_sharp_turn():
    p = pursuit()
    p.update(straight_path(0), 30 / 3.6, 0.0)
    normal = p.ld
    assert not p.turn
    p.update(arc_path(5), 30 / 3.6, 0.05)
    assert p.turn and p.ld < 0.65 * normal
    for i in range(5):
        p.update(straight_path(0), 30 / 3.6, 0.10 + i / 20)
    assert not p.turn and p.ld < normal                    # grows back slowly


@pytest.mark.parametrize("side", [1, -1])
def test_follows_the_bend_even_when_its_start_is_on_the_other_side(side):
    """As at 42 s in college_lane: the path starts on the right of the vehicle, but the lane goes left (and mirrored)."""
    x = np.arange(2.5, 6.5, 0.2)
    path = LanePath("both", np.stack([x, side * (-0.5 + 0.55 * (x - 2.5))], 1))
    p = pursuit()
    p.update(LanePath(), 30 / 3.6, 0.0)
    assert side * p.update(path, 30 / 3.6, 1.0) < -1


def drive(trk, kmh, visible=lambda s: (1, -1), delay=0.10, lag=0.08, start=0.0, assumed_kmh=None, rate=None, fps=16.7,
          proj=PROJ, pursuit_cfg=None, straight=CFG["straight"], heading=0.0, sent=None):
    """Closed loop: rendered mask -> path -> pure pursuit -> bicycle model without tyre slip.

    Returns the distance from the lane centre to the middle of the front axle at every step, and the smallest distance
    left between any of the four wheel centres and a line.
    """
    v, dt, base, track_w = kmh / 3.6, 0.02, VEH["wheelbase_m"], VEH["track_m"]
    est = LaneEstimator(proj, 2, LANE)
    ctl = PurePursuit(dict(VEH, max_wheel_rate_dps=rate or VEH["max_wheel_rate_dps"]), pursuit_cfg or CFG["pursuit"],
                      CAM["ahead_of_rear_axle_m"], straight)
    x, y, h, wheel, cmd, errors, room = 2.0, start, math.radians(heading), 0.0, 0.0, [], HALF
    queue = [0.0] * round(delay / dt)
    every = max(1, round(1 / fps / dt))
    k = at = 0
    goal = len(trk) - round(20 / 0.05)
    while at < goal and k < 5000:
        fx, fy = x + base * math.cos(h), y + base * math.sin(h)
        if k % every == 0:
            path = est.update(render(trk, fx, fy, h, visible(at * 0.05), proj), k * dt)
            cmd = ctl.update(path, (assumed_kmh or kmh) / 3.6, k * dt, speed_known=assumed_kmh is None)
            if sent is not None:
                sent.append(cmd)
        queue.append(cmd)
        wheel += min(max((queue.pop(0) - wheel) / lag, -200), 200) * dt
        h -= v / base * math.tan(math.radians(wheel)) * dt
        x, y, k = x + v * math.cos(h) * dt, y + v * math.sin(h) * dt, k + 1
        w = trk[max(0, at - 60): at + 200]
        for ahead in (0, base):
            for side in (-track_w / 2, 0, track_w / 2):
                wx = x + ahead * math.cos(h) - side * math.sin(h)
                wy = y + ahead * math.sin(h) + side * math.cos(h)
                i = np.argmin((w[:, 0] - wx) ** 2 + (w[:, 1] - wy) ** 2)
                e = -(wx - w[i, 0]) * math.sin(w[i, 2]) + (wy - w[i, 1]) * math.cos(w[i, 2])
                room = min(room, HALF - abs(e))
                if ahead and not side:
                    errors.append(e)
                    new_at = max(0, at - 60) + int(i)
        at = new_at
        if abs(errors[-1]) > HALF:
            break
    return np.array(errors), room


def assert_good(result, most=0.35):
    e, room = result
    assert np.abs(e).max() < most and np.abs(e[-20:]).max() < 0.10 and room > 0.3


@pytest.mark.parametrize("kmh", [10, 20, 30])
def test_stays_in_lane_on_the_rulebook_turns(kmh):
    assert_good(drive(track(25), kmh))


@pytest.mark.parametrize("kmh", [10, 30])
@pytest.mark.parametrize("side", [1, -1])
def test_stays_in_lane_with_one_line_from_the_first_turn_on(kmh, side):
    assert_good(drive(track(25), kmh, visible=lambda s: (side,) if s > 15 else (1, -1)))


def test_recovers_from_a_bad_start():
    assert np.abs(drive(track(25), 30, start=0.5)[0][-20:]).max() < 0.10


def test_copes_with_the_slowest_steering_the_rulebook_allows():
    assert_good(drive(track(25), 30, delay=0.20))


@pytest.mark.parametrize("angle", [90, -90])
@pytest.mark.parametrize("radius,kmh", [(4, 10), (4, 16), (5, 14), (6, 20), (8, 14)])
def test_sharp_turns_do_not_cut_the_corner(radius, kmh, angle):
    """Without a speed signal. After the turn it may still be settling when the track ends."""
    e, room = drive(track(radius, (angle,)), kmh, assumed_kmh=VEH["assumed_speed_kmh"])
    assert np.abs(e).max() < 0.55 and room > 0.4 and abs(e[-1]) < 0.35


def test_sharp_turn_with_a_camera_that_sees_less_of_the_ground_in_front():
    steep = GroundProjector.from_fov(65, 1280, 720, height_m=1.72, pitch_deg=18)
    assert drive(track(4, (90,)), 10, assumed_kmh=30, proj=steep)[1] > 0.3


def test_a_fixed_lookahead_would_cut_the_corner():
    fixed = dict(CFG["pursuit"], corner_cut_m=1e6)         # never shortened
    trk = track(4, (90,))
    assert drive(trk, 10, assumed_kmh=30, pursuit_cfg=fixed)[1] < 0.0 < drive(trk, 10, assumed_kmh=30)[1]


def centred_controller():
    return PurePursuit(VEH, CFG["pursuit"], CAM["ahead_of_rear_axle_m"], CFG["straight"])


def path_from(points, half=1.75):
    points = np.array(points, float)
    return LanePath("both", points, np.full((len(points), 2), half))


def lane_ahead(offset=0.0, slope=0.0, n=40):
    x = 2.0 + 0.25 * np.arange(n)
    return path_from(np.stack([x, offset + slope * (x - 2.0)], 1))


def run(ctl, path, frames, start=0):
    return [ctl.update(path, 5.0, (start + i) / 30) for i in range(frames)]


def test_wheels_stay_exactly_straight_on_a_straight_lane():
    ctl = centred_controller()
    run(ctl, lane_ahead(0.05), 10)
    assert ctl.centred and set(run(ctl, lane_ahead(0.3), 60, 10)[20:]) == {0.0}      # a small offset is left alone


@pytest.mark.parametrize("offset", [1.0, -1.0])
def test_centre_ends_at_once_when_the_vehicle_gets_close_to_a_line(offset):
    ctl = centred_controller()
    run(ctl, lane_ahead(), 10)
    angle = run(ctl, lane_ahead(offset), 30, 10)[-1]
    assert not ctl.centred and np.sign(angle) == -np.sign(offset) and abs(angle) > 1


@pytest.mark.parametrize("side", [1, -1])
def test_centre_ends_when_the_lane_bends(side):
    ctl = centred_controller()
    run(ctl, lane_ahead(), 10)
    x = 2.0 + 0.25 * np.arange(32)
    bend = path_from(np.stack([x, side * (x - 2.0) ** 2 / 12], 1))
    angle = run(ctl, bend, 30, 10)[-1]
    assert not ctl.centred and np.sign(angle) == -side and abs(angle) > 1


def test_one_odd_frame_does_not_end_centre():
    ctl = centred_controller()
    run(ctl, lane_ahead(), 10)
    x = 2.0 + 0.25 * np.arange(20)
    odd = path_from(np.stack([x, 0.5 * np.sin((x - 2.0) * 1.4)], 1))
    assert run(ctl, odd, 1, 10) + run(ctl, lane_ahead(), 5, 11) == [0.0] * 6


@pytest.mark.parametrize("start,heading", [(0.0, 0.0), (0.5, 0.0), (-0.8, 0.0), (0.0, 3.0)])
def test_long_straight_is_mostly_centre_and_stays_in_the_lane(start, heading):
    trk = np.stack([np.arange(0, 170, 0.05), np.zeros(3400), np.zeros(3400)], 1)
    sent = []
    errors, room = drive(trk, 30, start=start, heading=heading, assumed_kmh=30, sent=sent)
    assert np.mean(np.array(sent) == 0.0) > 0.6 and room > 0.25


def test_a_gentle_bend_can_end_centre_when_the_limit_is_set():
    """As in Sairam_lane: bends too gentle for the shape limits, but pure pursuit wants more than leave_deg."""
    x = 2.0 + 0.25 * np.arange(32)
    bend = path_from(np.stack([x, 0.4 + 0.04 * (x - 2.0)], 1))
    ctl = PurePursuit(VEH, CFG["pursuit"], CAM["ahead_of_rear_axle_m"], dict(CFG["straight"], leave_deg=0.8))
    run(ctl, lane_ahead(), 10)
    assert ctl.centred and run(ctl, bend, 30, 10)[-1] < -0.8 and not ctl.centred
