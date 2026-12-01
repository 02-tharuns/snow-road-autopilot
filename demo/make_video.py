"""Put two demo videos side by side (e.g. baseline vs snow model).

    python -m demo.make_video demo_baseline.mp4 demo_ours.mp4 --out side_by_side.mp4
"""
import argparse

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("left")
    ap.add_argument("right")
    ap.add_argument("--out", default="side_by_side.mp4")
    ap.add_argument("--width", type=int, default=960, help="width of each half")
    args = ap.parse_args()

    a, b = cv2.VideoCapture(args.left), cv2.VideoCapture(args.right)
    fps = a.get(cv2.CAP_PROP_FPS) or 20
    h = int(args.width * 720 / 1280)
    out = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * args.width, h))
    last_a = last_b = None
    frames = 0
    while True:
        ok_a, fa = a.read()
        ok_b, fb = b.read()
        if not ok_a and not ok_b:
            break
        last_a = fa if ok_a else last_a          # the shorter video freezes on its last frame
        last_b = fb if ok_b else last_b
        if last_a is None or last_b is None:
            continue
        frame = np.hstack([cv2.resize(last_a, (args.width, h)), cv2.resize(last_b, (args.width, h))])
        cv2.line(frame, (args.width, 0), (args.width, h), (255, 255, 255), 3)
        out.write(frame)
        frames += 1
    out.release()
    print(f"wrote {args.out} ({frames} frames, {frames / fps:.0f} s)")


if __name__ == "__main__":
    main()
