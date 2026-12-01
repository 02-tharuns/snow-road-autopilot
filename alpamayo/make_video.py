"""Step 3 (Windows, normal snowdrive environment): video comparing our lane path with Alpamayo's planned path.

    python -m alpamayo.make_video --rec C:\\Pulsemo\\alpamayo_rec --out demo_alpamayo.mp4
    python -m alpamayo.make_video --rec C:\\Pulsemo\\alpamayo_rec --show-reasoning

Between queries (every 0.5 s) the latest Alpamayo plan is moved along with the car, so it stays fixed to the road.
"""
import argparse
import json
import os
import textwrap

import cv2
import numpy as np

from lanes.birdseye import BirdsEye
from sim.common import intrinsics

OURS = (0, 0, 255)        # red (BGR)
ALP = (255, 160, 0)       # blue-ish


def alpamayo_in_current_frame(path_left, q_pos, q_rot, pos, rot, rear_axle):
    """Alpamayo path (query rear-axle frame, y left) -> current vehicle-centre frame, y right."""
    p = np.asarray(path_left)
    world = q_pos + p @ q_rot.T
    cur = (world - pos) @ rot            # rot.T applied to each row
    return np.stack([cur[:, 0] + rear_axle, -cur[:, 1]], 1)


def draw_path_on_image(img, bev, pts, color, scale_x, scale_y):
    pts = pts[pts[:, 0] > 2.5]
    if len(pts) < 2:
        return
    u, v, ok = bev.ground_to_image(pts[:, 0], pts[:, 1])
    px = np.stack([u[ok] * scale_x, v[ok] * scale_y], 1).astype(np.int32)
    if len(px) >= 2:
        cv2.polylines(img, [px], False, color, 5, cv2.LINE_AA)


def topdown(ours, alp, h=540, w=320, ppm=12):
    img = np.full((h, w, 3), 30, np.uint8)
    for m in range(0, 45, 5):                                       # distance grid
        y = h - 30 - int(m * ppm)
        cv2.line(img, (0, y), (w, y), (55, 55, 55), 1)
        cv2.putText(img, f"{m} m", (4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130, 130, 130), 1)

    def to_px(p):
        return np.stack([w / 2 + p[:, 1] * ppm, h - 30 - p[:, 0] * ppm], 1).astype(np.int32)

    for pts, color in ((ours, OURS), (alp, ALP)):
        if pts is not None and len(pts) > 1:
            cv2.polylines(img, [to_px(pts)], False, color, 3, cv2.LINE_AA)
    cv2.rectangle(img, (w // 2 - 8, h - 30), (w // 2 + 8, h - 6), (255, 255, 255), -1)
    return img


def label(img, s, org, scale=0.6, color=(255, 255, 255)):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", default=r"C:\Pulsemo\alpamayo_rec")
    ap.add_argument("--out", default="demo_alpamayo.mp4")
    ap.add_argument("--show-reasoning", action="store_true")
    args = ap.parse_args()

    track = json.load(open(os.path.join(args.rec, "track.json")))
    results = json.load(open(os.path.join(args.rec, "alpamayo_results.json")))
    frames, rear_axle, fps = track["frames"], track["rear_axle"], track["fps"]
    by_tick = {f["tick"]: f for f in frames}
    plans = sorted((r["tick"], r) for r in results.values())
    print(f"{len(frames)} frames, {len(plans)} Alpamayo plans")

    bev = BirdsEye(intrinsics(), cam_xyz=tuple(track["cam"]["xyz"]), pitch_deg=track["cam"]["pitch"])
    W, H = 960, 540
    out = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W + 320, H))
    pi = -1
    for f in frames:
        img = cv2.imread(os.path.join(args.rec, "frames", f"{f['tick']:05d}.jpg"))
        if img is None:
            continue
        sx, sy = W / img.shape[1], H / img.shape[0]
        img = cv2.resize(img, (W, H))
        while pi + 1 < len(plans) and plans[pi + 1][0] <= f["tick"]:
            pi += 1
        pos, rot = np.array(f["pos"]), np.array(f["rot"])
        ours = np.array(f["ours"]) if f["ours"] else None
        alp, plan = None, None
        if pi >= 0:
            qt, plan = plans[pi]
            q = by_tick.get(qt)
            if q is not None:
                alp = alpamayo_in_current_frame(plan["path"], np.array(q["pos"]), np.array(q["rot"]),
                                                pos, rot, rear_axle)
        if ours is not None:
            draw_path_on_image(img, bev, ours, OURS, sx, sy)
        if alp is not None:
            draw_path_on_image(img, bev, alp, ALP, sx, sy)

        label(img, f"Snow level {f['snow'] * 100:3.0f}%   speed {f['speed'] * 3.6:4.1f} km/h", (15, 30), 0.7)
        label(img, "Our lane path (snow-trained AI + Bezier)", (15, H - 50), 0.65, OURS)
        label(img, "NVIDIA Alpamayo 2 Edge planned path", (15, H - 20), 0.65, ALP)
        if args.show_reasoning and plan and plan.get("reasoning"):
            for k, line in enumerate(textwrap.wrap("Alpamayo: " + plan["reasoning"], 80)[:3]):
                label(img, line, (15, 65 + 25 * k), 0.55, (220, 220, 220))

        panel = topdown(ours, alp)
        label(panel, "top-down (metres)", (10, 22), 0.55)
        out.write(np.hstack([img, panel]))
    out.release()
    print("wrote", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
