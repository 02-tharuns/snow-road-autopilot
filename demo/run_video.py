"""Lane curves on a REAL winter video (e.g. the CADC dataset) - perception only, nothing is steered.

The same pipeline as the CARLA demo, minus the simulator and the snow painter (the snow is real):
    frame -> SegFormer AI -> bird's-eye view -> lane estimation (Bezier + lane memory) -> curves drawn on the video

Run from the repository folder (needs the trained model, so on the PC with PyTorch):

    1. Line up the camera once (no model needed). Move the sliders until the grid's lane lines run
       parallel to the real lane lines / road edges, then copy the printed values:
         python -m demo.run_video --input <CADC sequence>\\raw\\image_00\\data --calib <CADC>\\calib\\00.yaml --calibrate

    2. Run the model on the video:
         python -m demo.run_video --model models\\snow --input <...>\\image_00\\data --calib <...>\\00.yaml --fps 10 ^
                                  --height 1.9 --pitch -6 --hood 0.85 --label "Ours on CADC"

    Any dashcam video works too: --input clip.mp4 and --fov <horizontal field of view in degrees> instead of --calib.

--input  : a folder of images (sorted by name: png / jpg) or a video file.
--calib  : camera calibration in ROS camera_info / OpenCV YAML (camera_matrix + distortion_coefficients),
           as in the CADC calib folder. The image is undistorted with it.
--hood   : where the car's bonnet starts (fraction of the image height, 1 = no bonnet). Everything below it is
           ignored by the lane estimation: the AI never saw a bonnet in CARLA and paints it as part of our lane.
Keys: q / Esc = stop, space = pause.  Writes video_<label>.mp4.

There is no ground truth for lanes in CADC, so there is no score: this is a visual check of how well the
CARLA-trained model transfers to real snow.
"""
import argparse
import glob
import math
import os
import re
import time

import cv2
import numpy as np

from lanes.birdseye import BirdsEye
from lanes.estimator import LaneEstimator, _shift_polyline

OUT_W, OUT_H = 640, 360                  # the model was trained on 640x360 frames
CAM_X = 1.5                              # camera position in the vehicle frame (same as in CARLA)
BEV_COLORS = np.array([[40, 40, 40], [128, 64, 128], [0, 200, 0], [0, 255, 255], [0, 140, 255]], np.uint8)
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")


# ------------------------------------------------------------------ input
class FrameSource:
    """Frames from a folder of images or a video file."""

    def __init__(self, path, start=0, every=1):
        self.path, self.every = path, max(1, every)
        if os.path.isdir(path):
            self.files = sorted(f for f in glob.glob(os.path.join(path, "*")) if f.lower().endswith(IMG_EXT))
            if not self.files:
                raise SystemExit(f"no images found in {path}")
            self.files = self.files[start::self.every]
            self.cap, self.fps = None, None
        elif os.path.isfile(path):
            self.cap = cv2.VideoCapture(path)
            if not self.cap.isOpened():
                raise SystemExit(f"cannot open video {path}")
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.fps = fps / self.every if fps and fps > 0 else None
            self.files = None
        else:
            raise SystemExit(f"input not found: {path}")

    def __len__(self):
        if self.files is not None:
            return len(self.files)
        n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return max(0, n // self.every)

    def __iter__(self):
        if self.files is not None:
            for f in self.files:
                img = cv2.imread(f, cv2.IMREAD_COLOR)
                if img is not None:
                    yield img
            return
        i = 0
        while True:
            ok, img = self.cap.read()
            if not ok:
                return
            if i % self.every == 0:
                yield img
            i += 1

    def first(self):
        return next(iter(FrameSource(self.path)))


def load_calib(path):
    """camera_matrix (3x3) and distortion coefficients from a ROS / OpenCV YAML file (parsed as text)."""
    txt = open(path, encoding="utf-8", errors="ignore").read()

    def numbers(key):
        m = re.search(key + r"\s*:.*?data\s*:\s*\[([^\]]*)\]", txt, re.S)
        return [float(v) for v in re.split(r"[,\s]+", m.group(1).strip()) if v] if m else None

    k = numbers("camera_matrix")
    if not k or len(k) != 9:
        raise SystemExit(f"no 3x3 camera_matrix found in {path}")
    d = numbers("distortion_coefficients")
    return np.array(k, np.float64).reshape(3, 3), (np.array(d, np.float64) if d else None)


# ------------------------------------------------------------------ camera
class CameraModel:
    """Undistort -> scale -> crop to 640x360, and the matching bird's-eye view (flat road)."""

    def __init__(self, w, h, K, D=None, height=1.6, pitch=-6.0, yaw=0.0, crop_y=0.5, hood=1.0):
        self.w, self.h = w, h
        self.maps = None
        if D is not None and np.any(np.abs(D) > 1e-9):
            newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0)      # 0 = keep only valid pixels
            self.maps = cv2.initUndistortRectifyMap(K, D, None, newK, (w, h), cv2.CV_16SC2)
            K = newK
        self.K0 = K.astype(np.float64)
        self.set(height, pitch, yaw, crop_y, hood)

    def set(self, height, pitch, yaw, crop_y, hood=None):
        self.height, self.pitch, self.yaw, self.crop_y = height, pitch, yaw, crop_y
        if hood is not None:
            self.hood = hood
        s = max(OUT_W / self.w, OUT_H / self.h)
        self.size = (int(round(self.w * s)), int(round(self.h * s)))
        self.ox = (self.size[0] - OUT_W) // 2
        self.oy = int(round(crop_y * (self.size[1] - OUT_H)))
        K = self.K0.copy()
        K[:2] *= s
        K[0, 2] -= self.ox
        K[1, 2] -= self.oy
        K[0, 2] += K[0, 0] * math.tan(math.radians(yaw))     # small camera yaw, as a sideways image shift
        self.K = K
        self.bev = BirdsEye(K, cam_xyz=(CAM_X, 0.0, height), pitch_deg=pitch)
        # the real image is not centred on the principal point: recompute which bird's-eye cells are in view
        mx, my = self.bev.map_x, self.bev.map_y
        # bonnet: rows from hood_row down are not road (in the full frame, so it stays put when the crop changes)
        self.hood_row = int(np.clip(round(self.hood * self.size[1]) - self.oy, 0, OUT_H))
        self.bev.visible = (mx >= 0) & (mx < OUT_W - 1) & (my >= 0) & (my < min(OUT_H, self.hood_row) - 1)

    def prep(self, frame):
        if frame.shape[1] != self.w or frame.shape[0] != self.h:
            frame = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
        if self.maps is not None:
            frame = cv2.remap(frame, self.maps[0], self.maps[1], cv2.INTER_LINEAR)
        frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        return frame[self.oy:self.oy + OUT_H, self.ox:self.ox + OUT_W].copy()

    def project(self, pts):
        """Ground points (N,2) in the vehicle frame -> int pixel coords of the points in view."""
        if pts is None or len(pts) < 2:
            return None
        pts = np.asarray(pts, np.float64)
        u, v, ok = self.bev.ground_to_image(pts[:, 0], pts[:, 1])
        ok &= (v > -OUT_H) & (v < 2 * OUT_H) & (u > -2 * OUT_W) & (u < 3 * OUT_W)
        return np.stack([u[ok], v[ok]], 1).astype(np.int32) if ok.sum() >= 2 else None


def default_K(w, h, fov):
    f = w / (2.0 * math.tan(math.radians(fov) / 2.0))
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], np.float64)


# ------------------------------------------------------------------ drawing
def text(img, s, org, scale=0.6, color=(255, 255, 255), th=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def draw_grid(img, cam):
    """Ground grid for lining up the camera: 3.5 m lanes and distance marks."""
    for y in (-5.25, -1.75, 1.75, 5.25):
        px = cam.project(np.stack([np.linspace(4, 40, 80), np.full(80, y)], 1))
        if px is not None:
            cv2.polylines(img, [px], False, (0, 255, 0) if abs(y) < 2 else (0, 180, 255), 2, cv2.LINE_AA)
    for x in (5, 10, 15, 20, 30, 40):
        px = cam.project(np.stack([np.full(40, float(x)), np.linspace(-5.25, 5.25, 40)], 1))
        if px is not None:
            cv2.polylines(img, [px], False, (255, 255, 255), 1, cv2.LINE_AA)
            lbl = cam.project(np.array([[x, 1.75], [x, 1.8]]))        # label just right of our lane
            if x <= 20 and lbl is not None and 0 <= lbl[0, 1] < OUT_H - 20:
                text(img, f"{x} m", (int(min(lbl[0, 0] + 8, OUT_W - 50)), int(lbl[0, 1]) - 4), 0.45, th=1)
    hv = int(round(cam.K[1, 2] - cam.K[1, 1] * math.tan(math.radians(-cam.pitch))))   # horizon row
    cv2.line(img, (0, hv), (OUT_W, hv), (255, 0, 255), 1, cv2.LINE_AA)


def dashed(img, px, color, th=3, on=14, off=10):
    """Dashed polyline (pixel points)."""
    seg = np.linalg.norm(np.diff(px, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    for a in np.arange(0.0, s[-1], on + off):
        t = np.linspace(a, min(a + on, s[-1]), 6)
        pts = np.stack([np.interp(t, s, px[:, 0]), np.interp(t, s, px[:, 1])], 1).astype(np.int32)
        cv2.polylines(img, [pts], False, color, th, cv2.LINE_AA)


def draw_curves(img, cam, lane, lane_w):
    """The estimated lane on the real image: shaded corridor, lane boundaries and the centre line.
    While the lane is lost (only the last centre is held) just a dashed centre line is drawn."""
    center = lane.get("center")
    if lane["source"].startswith("lost"):
        px = cam.project(center)
        if px is not None:
            dashed(img, px, (0, 160, 255))
        return
    if center is not None and len(center) > 1:
        lp, rp = cam.project(_shift_polyline(center, -lane_w / 2)), cam.project(_shift_polyline(center, lane_w / 2))
        if lp is not None and rp is not None:
            shade = img.copy()
            cv2.fillPoly(shade, [np.vstack([lp, rp[::-1]])], (0, 200, 0))
            cv2.addWeighted(shade, 0.3, img, 0.7, 0, dst=img)
    for key in ("left", "right"):
        px = cam.project(lane.get(key))
        if px is not None:
            cv2.polylines(img, [px], False, (255, 150, 0), 2, cv2.LINE_AA)
    px = cam.project(center)
    if px is not None:
        cv2.polylines(img, [px], False, (0, 0, 255), 3, cv2.LINE_AA)


def draw_classes(img, cls_map, hood_row=OUT_H):
    color = BEV_COLORS[cls_map]
    m = cls_map > 1                                 # own lane, markings, roadside (road itself stays clear)
    out = img.copy()
    out[m] = cv2.addWeighted(img, 0.5, color, 0.5, 0)[m]
    road = cls_map == 1
    out[road] = cv2.addWeighted(img, 0.75, color, 0.25, 0)[road]
    if hood_row < OUT_H:                            # ignored bonnet area: darkened, with its top edge marked
        out[hood_row:] = (out[hood_row:] * 0.35).astype(np.uint8)
        cv2.line(out, (0, hood_row), (OUT_W, hood_row), (255, 255, 255), 1, cv2.LINE_AA)
        text(out, "ignored (bonnet)", (OUT_W - 190, min(OUT_H - 8, hood_row + 22)), 0.5, (200, 200, 200), 1)
    return out


def draw_bev(cam, lane, h_out):
    img = BEV_COLORS[lane["bev_cls"]].copy()
    img[~cam.bev.visible] //= 3
    k = 3
    img = cv2.resize(img, (img.shape[1] * k, img.shape[0] * k), interpolation=cv2.INTER_NEAREST)
    for key, color, th in (("left", (255, 150, 0), 2), ("right", (255, 150, 0), 2), ("center", (0, 0, 255), 3)):
        pts = lane.get(key)
        if pts is not None and len(pts) > 1:
            cv2.polylines(img, [(cam.bev.to_pixels(pts) * k).astype(np.int32)], False, color, th, cv2.LINE_AA)
    h, w = img.shape[:2]
    cv2.rectangle(img, (w // 2 - 9, h - 18), (w // 2 + 9, h), (255, 255, 255), -1)
    s = h_out / h
    return cv2.resize(img, (int(w * s), h_out), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ pipeline
class VideoLanes:
    """One frame in -> 1280x720 canvas out: [video + curves | AI classes] over [bird's-eye | info]."""

    def __init__(self, cam, predict, label, lanes="ego", fps=10.0, lane_smooth=0.35, keep_right=0.7,
                 max_lane_w=5.5):
        self.cam, self.predict, self.label = cam, predict, label
        self.est = LaneEstimator(cam.bev, mode=lanes, smooth=lane_smooth, keep_right_m=keep_right, max_lane_w=max_lane_w,
                                 mem_rate=min(0.2, 0.03 * 20.0 / fps))   # same memory time as at 20 FPS
        self.n, self.ms = 0, 0.0
        self.sources = {}

    def step(self, frame):
        img = self.cam.prep(frame)
        t0 = time.perf_counter()
        cls_map = self.predict(img)
        self.ms = 0.9 * self.ms + 0.1 * (time.perf_counter() - t0) * 1000 if self.n else \
            (time.perf_counter() - t0) * 1000
        lane_cls = cls_map
        if self.cam.hood_row < OUT_H:                    # the bonnet is not road
            lane_cls = cls_map.copy()
            lane_cls[self.cam.hood_row:] = 0
        lane = self.est.update(lane_cls)
        self.n += 1
        src = lane["source"]
        self.sources[src] = self.sources.get(src, 0) + 1
        lane_w = float(np.clip(lane.get("width") or 3.5, 2.5, 4.5)) if src.startswith("own lane") else 3.5

        left = img.copy()
        draw_curves(left, self.cam, lane, lane_w)
        text(left, "Real video + our lane", (12, 28), 0.7, (0, 220, 255))
        right = draw_classes(img, cls_map, self.cam.hood_row)
        text(right, "What the AI sees", (12, 28), 0.7, (0, 220, 255))
        top = np.hstack([left, right])

        bev = draw_bev(self.cam, lane, OUT_H)
        panel = np.zeros((OUT_H, 2 * OUT_W - bev.shape[1], 3), np.uint8)
        x0 = 24
        text(panel, self.label, (x0, 44), 1.0, (0, 220, 255))
        text(panel, f"Lane from: {src}", (x0, 100), 0.7)
        if lane.get("why"):
            text(panel, f"Own lane ignored: {lane['why']}", (x0, 140), 0.6, (120, 200, 255))
        ml, mr = lane.get("mem", (None, None))
        if ml is not None or mr is not None:
            fmt = lambda v: "-" if v is None else f"{abs(v):.1f} m"
            text(panel, f"Edge memory: left {fmt(ml)}  right {fmt(mr)}", (x0, 180), 0.6)
        text(panel, f"Frame {self.n}   AI {self.ms:.0f} ms/frame", (x0, 230), 0.6, (200, 200, 200))
        text(panel, "Recorded video: nothing is steered, no score", (x0, 280), 0.55, (170, 170, 170), 1)
        text(panel, "red = lane centre   blue = lane edges   green = our lane   dashed = lane lost, holding",
             (x0, 320), 0.5, (170, 170, 170), 1)
        return np.vstack([top, np.hstack([bev, panel])])


def calibrate(src, cam):
    """Sliders for camera height / pitch / yaw / crop on one frame, with a ground grid to line up."""
    win = "Line up the grid with the road (q = done)"
    frames = list(FrameSource(src.path, every=max(1, len(src) // 50)))[:50] if src.files is not None \
        else [src.first()]
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar("height cm", win, int(cam.height * 100), 300, lambda v: None)
    cv2.createTrackbar("pitch +15", win, int(round((cam.pitch + 15) * 10)), 300, lambda v: None)
    cv2.createTrackbar("yaw +5", win, int(round((cam.yaw + 5) * 10)), 100, lambda v: None)
    cv2.createTrackbar("crop %", win, int(cam.crop_y * 100), 100, lambda v: None)
    cv2.createTrackbar("hood %", win, int(round(cam.hood * 100)), 100, lambda v: None)
    cv2.createTrackbar("frame", win, 0, max(1, len(frames) - 1), lambda v: None)
    while True:
        h = max(50, cv2.getTrackbarPos("height cm", win)) / 100
        p = cv2.getTrackbarPos("pitch +15", win) / 10 - 15
        y = cv2.getTrackbarPos("yaw +5", win) / 10 - 5
        c = cv2.getTrackbarPos("crop %", win) / 100
        hd = cv2.getTrackbarPos("hood %", win) / 100
        if (h, p, y, c, hd) != (cam.height, cam.pitch, cam.yaw, cam.crop_y, cam.hood):
            cam.set(h, p, y, c, hd)
        img = cam.prep(frames[min(cv2.getTrackbarPos("frame", win), len(frames) - 1)])
        draw_grid(img, cam)
        if cam.hood_row < OUT_H:                         # bonnet line: put it where the bonnet starts
            cv2.line(img, (0, cam.hood_row), (OUT_W, cam.hood_row), (0, 0, 255), 2, cv2.LINE_AA)
            text(img, "bonnet", (OUT_W - 80, max(16, cam.hood_row - 6)), 0.5, (0, 0, 255), 1)
        text(img, f"--height {h:.2f} --pitch {p:.1f} --yaw {y:.1f} --crop-y {c:.2f} --hood {hd:.2f}",
             (10, 20), 0.5, th=1)
        cv2.imshow(win, cv2.resize(img, (OUT_W * 2, OUT_H * 2)))
        if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
            break
    cv2.destroyAllWindows()
    print(f"\ncamera: --height {cam.height:.2f} --pitch {cam.pitch:.1f} --yaw {cam.yaw:.1f} --crop-y {cam.crop_y:.2f}"
          f" --hood {cam.hood:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder of images, or a video file")
    ap.add_argument("--model", default=None, help="model folder (not needed with --calibrate)")
    ap.add_argument("--calib", default=None, help="camera calibration YAML (CADC calib/0X.yaml)")
    ap.add_argument("--fov", type=float, default=90.0, help="horizontal field of view if there is no --calib")
    ap.add_argument("--height", type=float, default=1.6, help="camera height above the road, m")
    ap.add_argument("--pitch", type=float, default=-6.0, help="camera pitch, degrees (negative = looking down)")
    ap.add_argument("--yaw", type=float, default=0.0, help="small camera yaw correction, degrees")
    ap.add_argument("--crop-y", type=float, default=0.5, help="which band of the image to keep: 0 = top, 1 = bottom")
    ap.add_argument("--hood", type=float, default=1.0,
                    help="where the bonnet starts, as a fraction of the image height (1 = no bonnet)")
    ap.add_argument("--calibrate", action="store_true", help="line up the camera with sliders, then exit")
    ap.add_argument("--fps", type=float, default=None, help="frame rate (default: from the video, or 10 = CADC)")
    ap.add_argument("--start", type=int, default=0, help="first frame")
    ap.add_argument("--every", type=int, default=1, help="use every n-th frame")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--lanes", choices=["ego", "markings"], default="ego",
                    help="ego = our method, markings = painted lines only (conventional)")
    ap.add_argument("--lane-smooth", type=float, default=0.35)
    ap.add_argument("--keep-right", type=float, default=0.7)
    ap.add_argument("--max-lane-width", type=float, default=5.5,
                    help="own lane wider than this (m) is treated as the whole road; 4.6 in CARLA, real snowy lanes look wider")
    ap.add_argument("--label", default=None)
    ap.add_argument("--video", default=None, help="output video (default video_<label>.mp4)")
    ap.add_argument("--no-show", action="store_true", help="don't open a window, only write the video")
    ap.add_argument("--realtime", action="store_true", help="play at the recording's speed")
    args = ap.parse_args()

    src = FrameSource(args.input, args.start, args.every)
    first = src.first()
    h, w = first.shape[:2]
    if args.calib:
        K, D = load_calib(args.calib)
    else:
        K, D = default_K(w, h, args.fov), None
    cam = CameraModel(w, h, K, D, args.height, args.pitch, args.yaw, args.crop_y, args.hood)

    if args.calibrate:
        calibrate(src, cam)
        return
    if not args.model:
        raise SystemExit("--model is required (or use --calibrate)")

    from perception.infer import LanePerception          # PyTorch only needed from here on
    perception = LanePerception(args.model)
    fps = args.fps or src.fps or 10.0
    label = args.label or f"{os.path.basename(args.model.rstrip(chr(92) + '/'))} on real video"
    pipe = VideoLanes(cam, lambda img: perception.predict(img)[0], label, args.lanes, fps,
                      args.lane_smooth, args.keep_right, args.max_lane_width)

    video_path = args.video or "video_" + re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_") + ".mp4"
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * OUT_W, 2 * OUT_H))
    win = "SnowDrive - real video"
    total = len(src) if not args.max_frames else min(len(src), args.max_frames)
    print(f"{total} frames at {fps:g} FPS -> {video_path}")
    t_start = time.perf_counter()
    try:
        for i, frame in enumerate(src):
            if args.max_frames and i >= args.max_frames:
                break
            t0 = time.perf_counter()
            canvas = pipe.step(frame)
            writer.write(canvas)
            if not args.no_show:
                cv2.imshow(win, canvas)
                wait = int(1000 / fps - (time.perf_counter() - t0) * 1000) if args.realtime else 1
                key = cv2.waitKey(max(1, wait)) & 0xFF
                if key == ord(" "):
                    key = cv2.waitKey(0) & 0xFF
                if key in (ord("q"), 27):
                    break
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{total}  AI {pipe.ms:.0f} ms/frame")
    finally:
        writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()
    n = max(1, pipe.n)
    print(f"\nRESULT {label}: {pipe.n} frames, {pipe.n / (time.perf_counter() - t_start):.1f} FPS overall, "
          f"AI {pipe.ms:.0f} ms/frame")
    for s, c in sorted(pipe.sources.items(), key=lambda kv: -kv[1]):
        print(f"  lane from {s:32s} {100 * c / n:5.1f}%")
    print(f"video: {video_path}")


if __name__ == "__main__":
    main()
