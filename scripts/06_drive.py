"""
06_drive.py - perception + steering: camera -> mask -> lane path in metres -> adaptive pure pursuit -> S:<angle>

  python 06_drive.py --weights runs/run1/best.pt --video clip.mp4 --show           (watch what it would steer)
  python 06_drive.py --weights runs/run1/best.pt --video clip.mp4 --smooth          (watch it smoothly at normal speed)
  python 06_drive.py --weights runs/run1/best.pt --video clip.mp4 --show --realtime (skip frames like a live camera)
  python 06_drive.py --weights runs/run1/best.pt --video clip.mp4 --out drive.mp4 --log drive.csv
  python 06_drive.py --weights runs/run1/best.pt --zed --show                      (live ZED 2i, sends nothing)
  python 06_drive.py --weights runs/run1/best.pt --zed --port /dev/ttyUSB0         (live, STEERS THE VEHICLE)

In the window: q or Esc = stop, space = pause. The thin light blue line is straight ahead, the red dot is the aim point. Vehicle and camera values are in vehicle.yaml next to this script.
--port is refused until they are marked as confirmed there. Wheel angles are at the road wheels, + = right.

Latency is the time from having the picture to having the steering angle. It does not include the camera itself, the
serial link or the drawing. On a computer without an NVIDIA GPU, "pip install openvino" makes the network much faster;
it is used automatically when installed. The masks are the same apart from rounding.
"""
import argparse
import csv
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import yaml

from lane_common import colorize, content_box_from_video, load_model, pick_device, prepare_frame, to_tensor_image
from lane_geometry import GroundProjector, LaneEstimator
from pure_pursuit import PurePursuit
from steering_link import SteeringLink

HERE = Path(__file__).resolve().parent
CENTRE_DEG = 0.3      # a wheel angle smaller than this is shown as CENTRE


class VideoSource:
    """Frames and their time stamps from a file. Black bars are cut off as in 05_predict.py."""

    def __init__(self, path, camera, zed_left, realtime):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.zed_left, self.realtime, self.n, self.start = zed_left, realtime, 0, None
        y0, y1, x0, x1 = content_box_from_video(self.cap)
        if zed_left:
            half = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
            x0, x1 = min(x0, half), min(x1, half)
        self.box = (y0, y1, x0, x1)
        self.projector = GroundProjector.from_fov(camera["hfov_deg"], x1 - x0, y1 - y0, height_m=camera["height_m"],
                                                  pitch_deg=camera["pitch_deg"], lateral_offset_m=camera["lateral_offset_m"],
                                                  yaw_deg=camera["yaw_deg"])

    def read(self):
        if self.realtime:                                        # drop the frames a live camera would have moved past
            self.start = self.start or time.monotonic()
            while (self.n + 1) / self.fps < time.monotonic() - self.start and self.cap.grab():
                self.n += 1
            time.sleep(max(0.0, self.n / self.fps - (time.monotonic() - self.start)))
        ok, f = self.cap.read()
        if not ok:
            return None, 0.0
        self.n += 1
        return prepare_frame(f, box=self.box, zed_left=self.zed_left), (self.n - 1) / self.fps

    def close(self):
        self.cap.release()


class ZedSource:
    """Left picture of a live ZED 2i, already undistorted by the ZED SDK, with the SDK's own calibration."""

    fps = 30.0

    def __init__(self, camera):
        import pyzed.sl as sl
        self.sl, self.cam, self.mat, self.run = sl, sl.Camera(), sl.Mat(), sl.RuntimeParameters()
        init = sl.InitParameters()
        init.camera_resolution = sl.RESOLUTION.HD720
        init.camera_fps = int(self.fps)
        init.depth_mode = sl.DEPTH_MODE.NONE                     # we do not use depth, so leave the GPU to the network
        err = self.cam.open(init)
        if err != sl.ERROR_CODE.SUCCESS:
            raise SystemExit(f"cannot open the ZED camera: {err}")
        conf = self.cam.get_camera_information().camera_configuration
        k, size = conf.calibration_parameters.left_cam, conf.resolution
        self.projector = GroundProjector(k.fx, k.fy, k.cx, k.cy, size.width, size.height, height_m=camera["height_m"],
                                         pitch_deg=camera["pitch_deg"], lateral_offset_m=camera["lateral_offset_m"],
                                         yaw_deg=camera["yaw_deg"])

    def read(self):
        if self.cam.grab(self.run) != self.sl.ERROR_CODE.SUCCESS:
            return None, 0.0
        self.cam.retrieve_image(self.mat, self.sl.VIEW.LEFT)
        return cv2.cvtColor(self.mat.get_data(), cv2.COLOR_BGRA2BGR), time.monotonic()

    def close(self):
        self.cam.close()


class Network:
    """The trained network: PyTorch on an NVIDIA GPU, else OpenVINO when it is installed, else PyTorch."""

    def __init__(self, weights, engine):
        self.dev = pick_device()
        self.model, self.cfg = load_model(weights, self.dev)
        self.name, self.ov = f"torch {self.dev}", None
        if engine == "openvino" or (engine == "auto" and self.dev == "cpu"):
            try:
                import openvino
                example = torch.zeros(1, 3, self.cfg["height"], self.cfg["width"])
                converted = openvino.convert_model(torch.export.export(self.model.to("cpu"), (example,)))
                self.ov = openvino.Core().compile_model(converted, "CPU", {"PERFORMANCE_HINT": "LATENCY"})
                self.name = "openvino cpu"
            except Exception as e:
                if engine == "openvino":
                    raise SystemExit(f"OpenVINO cannot be used: {e}")
                print(f"running on PyTorch, which is slower: OpenVINO cannot be used ({type(e).__name__}: {str(e)[:80]})")
                self.model.to(self.dev)
        for _ in range(3):                                       # the first runs are slow: do them before driving
            self.mask(np.zeros((self.cfg["height"], self.cfg["width"], 3), np.uint8))

    @torch.no_grad()
    def mask(self, bgr):
        x = to_tensor_image(bgr, self.cfg["width"], self.cfg["height"])[None]
        if self.ov is not None:
            return self.ov([x])[0][0].argmax(0).astype(np.uint8)
        return self.model(torch.from_numpy(x).to(self.dev)).argmax(1)[0].cpu().numpy().astype(np.uint8)


def paint_mask(frame, mask, classes, alpha=0.45):
    """Same picture as lane_common.overlay, several times faster: the colours are blended by OpenCV."""
    size = (frame.shape[1], frame.shape[0])
    colour = cv2.resize(colorize(mask, classes), size, interpolation=cv2.INTER_NEAREST)
    found = cv2.resize((mask > 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    view = frame.copy()
    cv2.copyTo(cv2.addWeighted(colour, alpha, frame, 1 - alpha, 0), found, view)
    return view


def draw(frame, mask, classes, projector, path, pursuit, angle, ms):
    view = paint_mask(frame, mask, classes)
    s = frame.shape[1] / 1280
    x = np.arange(projector.h, 12.0, 0.25)                       # thin line: where the vehicle goes with straight wheels
    u, v = projector.to_image(x, 0 * x)
    cv2.polylines(view, [np.stack([u, v], 1).round().astype(np.int32)], False, (255, 255, 0), max(1, round(2 * s)), cv2.LINE_AA)
    if path.ok:
        u, v = projector.to_image(path.points[:, 0], path.points[:, 1])
        colour = (0, 120, 255) if pursuit.turn and not pursuit.centred else (255, 80, 0)
        cv2.polylines(view, [np.stack([u, v], 1).round().astype(np.int32)], False, colour, max(2, round(5 * s)), cv2.LINE_AA)
    side = "CENTRE" if abs(angle) < CENTRE_DEG else "RIGHT" if angle > 0 else "LEFT"
    seen = {"left": "left line seen", "right": "right line seen", "held": "lane from memory", "lost": "NO LANE"}
    lines = [f"steer {abs(angle):.1f} deg {side}   {seen.get(path.status, 'both lines seen')}   latency {ms:.0f} ms"]
    if pursuit.target:
        u, v = projector.to_image(*pursuit.target)
        cv2.circle(view, (int(u), int(v)), max(4, round(10 * s)), (0, 0, 255), -1, cv2.LINE_AA)
        bend = f"bend ahead: radius {1 / abs(pursuit.curve):.0f} m {'left' if pursuit.curve > 0 else 'right'}" if abs(pursuit.curve) > 0.01 else "straight"
        lines.append("lane straight ahead: wheels stay straight" if pursuit.centred else
                     f"{'TURN: look-ahead shortened to' if pursuit.turn else 'look-ahead'} {pursuit.ld:.1f} m   {bend}")
        y = pursuit.target[1]
        lines.append(f"lane centre at the red dot: {abs(y):.1f} m {'left' if y > 0 else 'right'} of straight ahead")
    edge = max(1, round(2 * s))
    for i, text in enumerate(lines):                             # white on a black edge: the same letters, shifted a little each way
        x, y = int(20 * s), int((40 + 38 * i) * s)
        for dx, dy, colour in [(a, b, (0, 0, 0)) for a in (-edge, 0, edge) for b in (-edge, 0, edge)] + [(0, 0, (255, 255, 255))]:
            cv2.putText(view, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, colour, max(1, round(2 * s)), cv2.LINE_AA)
    return view


def show(view):
    """Live window. Returns False when the user asks to stop."""
    cv2.imshow("Lane Keep Assist  (q = quit, space = pause)", view)
    key = cv2.waitKey(1) & 0xFF
    while key == ord(" "):
        key = cv2.waitKey(50) & 0xFF
        key = ord(" ") if key == 255 else 0 if key == ord(" ") else key
    return key not in (ord("q"), 27)


def play_smooth(source, net, classes, estimator, pursuit, speed, max_frames):
    """Watch a video at its own speed with every picture shown. The network runs beside it on the newest picture, as with a
    live camera. Pictures are shown a moment later, so that each one gets the result that was measured closest to it."""
    lock, stop = threading.Lock(), threading.Event()
    newest, results, seen, times, failed = [None], deque(maxlen=60), {}, [], []

    def work():
        done = -1.0
        try:
            while not stop.is_set():
                with lock:
                    job = newest[0]
                if job is None or job[0] <= done:
                    time.sleep(0.002)
                    continue
                done, frame = job
                t0 = time.monotonic()
                mask = net.mask(frame)
                path = estimator.update(mask, done)
                angle = pursuit.update(path, speed, done)
                ms = 1000 * (time.monotonic() - t0)
                state = SimpleNamespace(turn=pursuit.turn, target=pursuit.target, ld=pursuit.ld, curve=pursuit.curve,
                                        centred=pursuit.centred)
                with lock:
                    results.append((done, mask, path, state, angle, ms))
                times.append(ms)
                seen[path.status] = seen.get(path.status, 0) + 1
        except Exception as e:                                   # show it in the main thread instead of freezing the picture
            failed.append(e)

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    title, waiting, shown, ended, delay = "Lane Keep Assist  (q = quit, space = pause)", deque(), 0, False, 0.25
    start = time.monotonic()
    try:
        while not failed and (waiting or not ended):
            now = time.monotonic() - start
            while not ended and source.n / source.fps <= now:
                frame, t = source.read()
                if frame is None or (max_frames and source.n > max_frames):
                    ended = True
                    break
                waiting.append((t, frame))
                with lock:
                    newest[0] = (t, frame)
            due = None
            while waiting and waiting[0][0] <= now - delay:      # normally one; more only if the computer falls behind
                due = waiting.popleft()
            if due:
                with lock:
                    best = min(results, key=lambda r: abs(r[0] - due[0]), default=None)
                view = due[1]
                if best:
                    _, mask, path, state, angle, ms = best
                    view = draw(due[1], mask, classes, source.projector, path, state, angle, ms)
                cv2.imshow(title, view)
                shown += 1
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                paused = time.monotonic()
                while key == ord(" ") or key == 255:
                    key = cv2.waitKey(50) & 0xFF
                    if key == ord(" "):
                        key = 0
                start += time.monotonic() - paused
            if key in (ord("q"), 27):
                break
    finally:
        stop.set()
        worker.join(timeout=2)
        source.close()
        cv2.destroyAllWindows()
    if failed:
        raise failed[0]
    if times:
        took = time.monotonic() - start
        print(f"shown {shown} pictures in {took:.0f} s ({shown / took:.0f} per second, the video has {source.fps:.0f}). "
              f"The network checked {len(times)} of them ({len(times) / took:.0f} per second) on {net.name}, typical latency {np.median(times):.0f} ms")
        print("lane status:", ", ".join(f"{k} {100 * v / len(times):.0f}%" for k, v in sorted(seen.items(), key=lambda kv: -kv[1])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video"); src.add_argument("--zed", action="store_true")
    ap.add_argument("--zed-left", action="store_true", help="the video is a ZED side-by-side recording")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--config", default=str(HERE / "vehicle.yaml"))
    ap.add_argument("--engine", choices=("auto", "torch", "openvino"), default="auto")
    ap.add_argument("--realtime", action="store_true", help="video: skip frames to keep up with the clock, like a live camera")
    ap.add_argument("--smooth", action="store_true", help="video: watch every picture at normal speed, network running beside it")
    ap.add_argument("--port", help="serial port of the steering controller; without it nothing is sent")
    ap.add_argument("--out", help="write a video"); ap.add_argument("--log", help="write a CSV file")
    ap.add_argument("--show", action="store_true"); ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    if a.port and a.video:
        ap.error("--port works only with the live camera, never with a recorded video")
    if a.smooth and (a.zed or a.out or a.log or a.realtime):
        ap.error("--smooth is only for watching a video: use it without --zed, --out, --log and --realtime")
    if a.port and cfg["confirmed"] is not True:
        ap.error(f"check the CONFIRM values in {a.config} on the vehicle and set 'confirmed: true' before steering")

    net = Network(a.weights, a.engine)
    classes = net.cfg["classes"]
    cam, veh = cfg["camera"], cfg["vehicle"]
    source = ZedSource(cam) if a.zed else VideoSource(a.video, cam, a.zed_left, a.realtime)
    estimator = LaneEstimator(source.projector, classes.index("lane"), cfg["lane"])
    pursuit = PurePursuit(veh, cfg["pursuit"], cam["ahead_of_rear_axle_m"], cfg.get("straight"))
    speed = veh["assumed_speed_kmh"] / 3.6                       # replace with the measured speed once it is connected
    if a.smooth:
        play_smooth(source, net, classes, estimator, pursuit, speed, a.max_frames)
        return
    link = writer = log = None
    n, seen, times = 0, {}, []
    try:
        if a.port:
            link = SteeringLink.open(a.port, veh["steering_ratio"], cfg["link"], veh["max_wheel_rate_dps"])
        if a.log:
            log = open(a.log, "w", newline="")
            table = csv.writer(log)
            table.writerow(["time_s", "status", "centre_offset_m", "heading_deg", "wheel_deg", "lookahead_m", "turn", "curvature_1pm",
                            "network_ms", "steering_ms"])
        while not (a.max_frames and n >= a.max_frames):
            frame, t = source.read()
            if frame is None:                                    # end of the video, or the camera failed: stop
                break
            t0 = time.monotonic()
            mask = net.mask(frame)
            t1 = time.monotonic()
            path = estimator.update(mask, t)
            angle = pursuit.update(path, speed, t)
            if link:
                link.set(angle)
            t2 = time.monotonic()
            n += 1
            times.append((1000 * (t1 - t0), 1000 * (t2 - t1)))
            seen[path.status] = seen.get(path.status, 0) + 1
            if log:
                table.writerow([f"{t:.3f}", path.status, f"{path.offset_m:.3f}", f"{path.heading_deg:.2f}",
                                f"{angle:.2f}", f"{pursuit.ld or 0:.2f}", int(pursuit.turn), f"{pursuit.curve:.3f}",
                                f"{times[-1][0]:.1f}", f"{times[-1][1]:.1f}"])
            if a.out or a.show:
                view = draw(frame, mask, classes, source.projector, path, pursuit, angle, sum(times[-1]))
                if a.out:
                    view = view[: view.shape[0] // 2 * 2, : view.shape[1] // 2 * 2]
                    if writer is None:
                        writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), source.fps, view.shape[1::-1])
                    writer.write(view)
                if a.show and not show(view):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if link:
            link.close()
        source.close()
        if writer:
            writer.release()
        if log:
            log.close()
        if a.show:
            cv2.destroyAllWindows()
    if n:
        total = np.sum(times, 1)
        print(f"{n} frames on {net.name}. Latency: typical {np.median(total):.0f} ms, slowest 5% above {np.percentile(total, 95):.0f} ms "
              f"(network {np.median(times, 0)[0]:.0f} ms, path + steering {np.median(times, 0)[1]:.1f} ms)")
        print("lane status:", ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in sorted(seen.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
