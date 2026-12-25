"""
06_drive.py - perception + steering: camera -> mask -> lane path in metres -> pure pursuit -> S:<angle>

  python scripts/06_drive.py --video my_video.mp4 --out drive.mp4       (watch what it would steer, sends nothing)
  python scripts/06_drive.py --zed --show                               (live ZED 2i, sends nothing)
  python scripts/06_drive.py --zed --port /dev/ttyUSB0                  (live, STEERS THE VEHICLE)

Vehicle and camera values are in config/vehicle.yaml. --port is refused until they are marked as confirmed there.
--log file.csv writes one line per frame. Wheel angles are in degrees at the road wheels, + = right.
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from lane_common import content_box_from_video, load_model, overlay, pick_device, prepare_frame, to_tensor_image
from lane_geometry import GroundProjector, LaneEstimator
from pure_pursuit import PurePursuit
from steering_link import SteeringLink

ROOT = Path(__file__).resolve().parent.parent


class VideoSource:
    """Frames and their time stamps from a file. Black bars are cut off as in 05_predict.py."""

    def __init__(self, path, camera, zed_left):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.zed_left, self.n = zed_left, 0
        y0, y1, x0, x1 = content_box_from_video(self.cap)
        if zed_left:
            half = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
            x0, x1 = min(x0, half), min(x1, half)
        self.box = (y0, y1, x0, x1)
        self.projector = GroundProjector.from_fov(camera["hfov_deg"], x1 - x0, y1 - y0, height_m=camera["height_m"],
                                                  pitch_deg=camera["pitch_deg"], lateral_offset_m=camera["lateral_offset_m"])

    def read(self):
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
                                         pitch_deg=camera["pitch_deg"], lateral_offset_m=camera["lateral_offset_m"])

    def read(self):
        if self.cam.grab(self.run) != self.sl.ERROR_CODE.SUCCESS:
            return None, 0.0
        self.cam.retrieve_image(self.mat, self.sl.VIEW.LEFT)
        return cv2.cvtColor(self.mat.get_data(), cv2.COLOR_BGRA2BGR), time.monotonic()

    def close(self):
        self.cam.close()


@torch.no_grad()
def predict_mask(model, bgr, cfg, dev):
    x = torch.from_numpy(to_tensor_image(bgr, cfg["width"], cfg["height"]))[None].to(dev)
    return model(x).argmax(1)[0].cpu().numpy().astype(np.uint8)


def draw(frame, mask, classes, projector, path, pursuit, angle):
    big = cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    view = overlay(frame, big, classes)
    if path.ok:
        x = np.linspace(max(path.x_min, 0.5), path.x_max, 40)
        u, v = projector.to_image(x, np.polyval(path.coef, x))
        cv2.polylines(view, [np.stack([u, v], 1).round().astype(np.int32)], False, (255, 80, 0), 4, cv2.LINE_AA)
    if pursuit.target:
        u, v = projector.to_image(*pursuit.target)
        cv2.circle(view, (int(u), int(v)), 9, (0, 0, 255), -1, cv2.LINE_AA)
    text = f"lane {path.status.upper()}   steer {abs(angle):.1f} deg {'RIGHT' if angle > 0 else 'LEFT'}"
    if path.ok:
        text += f"   centre {abs(path.offset_m):.2f} m {'left' if path.offset_m > 0 else 'right'}"
    s = frame.shape[1] / 1280
    for colour, thick in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(view, text, (int(20 * s), int(40 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, colour,
                    max(1, round(thick * s)), cv2.LINE_AA)
    return view


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video"); src.add_argument("--zed", action="store_true")
    ap.add_argument("--zed-left", action="store_true", help="the video is a ZED side-by-side recording")
    ap.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"))
    ap.add_argument("--config", default=str(ROOT / "config" / "vehicle.yaml"))
    ap.add_argument("--port", help="serial port of the steering controller; without it nothing is sent")
    ap.add_argument("--out", help="write a video"); ap.add_argument("--log", help="write a CSV file")
    ap.add_argument("--show", action="store_true"); ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    if a.port and a.video:
        ap.error("--port works only with the live camera, never with a recorded video")
    if a.port and cfg["confirmed"] is not True:
        ap.error(f"check the CONFIRM values in {a.config} on the vehicle and set 'confirmed: true' before steering")

    dev = pick_device()
    model, net = load_model(a.weights, dev)
    predict_mask(model, np.zeros((net["height"], net["width"], 3), np.uint8), net, dev)      # slow first run, before driving
    cam, veh = cfg["camera"], cfg["vehicle"]
    source = ZedSource(cam) if a.zed else VideoSource(a.video, cam, a.zed_left)
    estimator = LaneEstimator(source.projector, net["classes"].index("lane"), cfg["lane"])
    pursuit = PurePursuit(veh, cfg["pursuit"], cam["ahead_of_rear_axle_m"])
    speed = veh["assumed_speed_kmh"] / 3.6                       # replace with the measured speed once it is connected
    link = writer = log = None
    n, busy = 0, 0.0
    seen = {}
    try:
        if a.port:
            link = SteeringLink.open(a.port, veh["steering_ratio"], cfg["link"], veh["max_wheel_rate_dps"])
        if a.log:
            log = open(a.log, "w", newline="")
            table = csv.writer(log)
            table.writerow(["time_s", "status", "centre_offset_m", "heading_deg", "wheel_deg", "loop_ms"])
        while not (a.max_frames and n >= a.max_frames):
            frame, t = source.read()
            if frame is None:                                    # end of the video, or the camera failed: stop
                break
            t0 = time.monotonic()
            mask = predict_mask(model, frame, net, dev)
            path = estimator.update(mask, t)
            angle = pursuit.update(path, speed, t)
            if link:
                link.set(angle)
            dt = time.monotonic() - t0
            n, busy = n + 1, busy + dt
            seen[path.status] = seen.get(path.status, 0) + 1
            if log:
                table.writerow([f"{t:.3f}", path.status, f"{path.offset_m:.3f}", f"{path.heading_deg:.2f}",
                                f"{angle:.2f}", f"{1000 * dt:.1f}"])
            if a.out or a.show:
                view = draw(frame, mask, net["classes"], source.projector, path, pursuit, angle)
                if a.out:
                    view = view[: view.shape[0] // 2 * 2, : view.shape[1] // 2 * 2]
                    if writer is None:
                        writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), source.fps, view.shape[1::-1])
                    writer.write(view)
                if a.show:
                    cv2.imshow("Lane Keep Assist (q = stop)", view)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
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
        print(f"{n} frames, {1000 * busy / n:.0f} ms per frame on {dev} (perception + steering)")
        print("lane status:", ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in sorted(seen.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
