"""Automatic training-data collection (run overnight).

A car drives on autopilot through several towns. Every few simulation steps we save:
    rgb/<id>.jpg     clean camera image (snow is added later, during training, at random levels)
    tags/<id>.png    CARLA semantic tags (needed to add snow)
    label/<id>.png   training label: 0 background, 1 road, 2 ego lane, 3 lane marking
    meta.csv         town, weather, speed, steering, lane offset, junction flag ...

Run from the snowdrive folder, with CARLA running (ideally started with -RenderOffScreen):
    python -m sim.collect_data --out C:\\Pulsemo\\data\\raw --frames-per-town 2000

Safe to stop with Ctrl+C at any time; already saved frames are kept. Re-running appends.
"""
import argparse
import csv
import math
import os
import random
import time

import cv2

from sim import common as C

DEFAULT_TOWNS = "Town01,Town03,Town04,Town05,Town10HD,Town02"  # Town02 = held-out test town


def lane_offset_and_heading(world_map, vehicle):
    """Signed distance (m, + = right of lane centre) and heading error (deg) w.r.t. the lane."""
    tf = vehicle.get_transform()
    wp = world_map.get_waypoint(tf.location, project_to_road=True)
    d = tf.location - wp.transform.location
    rv = wp.transform.get_right_vector()
    offset = d.x * rv.x + d.y * rv.y
    heading = (tf.rotation.yaw - wp.transform.rotation.yaw + 180) % 360 - 180
    return offset, heading


def collect_town(client, town, args, writer, counter, rng):
    world = C.load_town(client, town)
    world_map = world.get_map()
    tm = client.get_trafficmanager(args.tm_port)
    tm.set_random_device_seed(args.seed)
    K = C.intrinsics()
    spawn_points = world_map.get_spawn_points()

    saved = 0
    t_town = time.time()
    with C.SyncMode(world, tm, fps=20):
        while saved < args.frames_per_town:
            # --- (re)spawn the car somewhere new with new weather
            world.set_weather(C.random_weather(rng))
            actors = []
            try:
                vehicle = C.spawn_vehicle(world, rng.choice(spawn_points))
                actors.append(vehicle)
                cam, q_rgb = C.spawn_camera(world, vehicle, C.FRONT_CAM, "rgb")
                sem, q_sem = C.spawn_camera(world, vehicle, C.FRONT_CAM, "semantic")
                actors += [cam, sem]
                vehicle.set_autopilot(True, tm.get_port())
                tm.ignore_lights_percentage(vehicle, 100)
                tm.ignore_signs_percentage(vehicle, 100)
                tm.auto_lane_change(vehicle, False)
                tm.vehicle_percentage_speed_difference(vehicle, rng.uniform(-20, 20))

                for _ in range(40):  # let the car settle and start moving
                    world.tick()

                tick, stuck, segment_saved = 0, 0, 0
                while segment_saved < args.frames_per_segment and saved < args.frames_per_town:
                    if args.max_minutes and time.time() - t_town > args.max_minutes * 60:
                        print(f"  {town}: time limit reached")
                        return saved
                    frame = world.tick()
                    rgb_img = C.get_frame(q_rgb, frame)
                    sem_img = C.get_frame(q_sem, frame)
                    tick += 1

                    speed = C.vehicle_speed(vehicle)
                    stuck = stuck + 1 if speed < 0.5 else 0
                    if stuck > 200:  # 10 s without moving -> respawn
                        print("  car stuck, respawning")
                        break
                    if tick % args.save_every or speed < 2.0:
                        continue

                    ego, info = C.ego_lane_mask(world_map, vehicle.get_location(), rgb_img.transform, K, details=True)
                    junction = info["junction"]
                    if args.bends:
                        # only corners / sharp bends with ONE way through (label is unambiguous there)
                        if info["branching"] or not (junction or info["turn_deg"] > 30):
                            continue
                    elif junction and not args.keep_junctions:
                        continue  # ego-lane label is ambiguous at junctions

                    rgb = C.to_bgr(rgb_img)
                    tags = C.to_tags(sem_img)
                    label = C.build_label(tags, ego)
                    if (label == C.CLS_EGO_LANE).sum() < 500:
                        continue  # lane not visible (occluded / steep turn)

                    fid = f"{town}_{counter[0]:07d}"
                    cv2.imwrite(os.path.join(args.out, "rgb", fid + ".jpg"), rgb, [cv2.IMWRITE_JPEG_QUALITY, 93])
                    cv2.imwrite(os.path.join(args.out, "tags", fid + ".png"), tags)
                    cv2.imwrite(os.path.join(args.out, "label", fid + ".png"), label)

                    ctrl = vehicle.get_control()
                    offset, heading = lane_offset_and_heading(world_map, vehicle)
                    w = world.get_weather()
                    writer.writerow([fid, town, f"{speed:.2f}", f"{ctrl.steer:.4f}", f"{ctrl.throttle:.3f}",
                                     f"{ctrl.brake:.3f}", f"{offset:.3f}", f"{heading:.2f}", int(junction),
                                     f"{w.sun_altitude_angle:.1f}", f"{w.cloudiness:.1f}"])
                    counter[0] += 1
                    saved += 1
                    segment_saved += 1
                    if saved % 100 == 0:
                        print(f"  {town}: {saved}/{args.frames_per_town} frames")
            finally:
                C.destroy(actors)
                world.tick()
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8000)
    ap.add_argument("--out", default=r"C:\Pulsemo\data\raw")
    ap.add_argument("--towns", default=DEFAULT_TOWNS)
    ap.add_argument("--frames-per-town", type=int, default=2000)
    ap.add_argument("--frames-per-segment", type=int, default=300, help="respawn + new weather after this many")
    ap.add_argument("--save-every", type=int, default=5, help="save every N ticks (20 ticks = 1 s)")
    ap.add_argument("--keep-junctions", action="store_true")
    ap.add_argument("--bends", action="store_true",
                    help="save only sharp bends and single-path corners (extra training data for corners)")
    ap.add_argument("--max-minutes", type=float, default=0, help="time limit per town (0 = none)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for sub in ("rgb", "tags", "label"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    meta_path = os.path.join(args.out, "meta.csv")
    new_file = not os.path.exists(meta_path)
    existing = 0 if new_file else max(0, sum(1 for _ in open(meta_path)) - 1)

    rng = random.Random(args.seed + existing)
    client = C.connect(args.host, args.port, timeout=60.0)
    counter = [existing]
    t0 = time.time()
    with open(meta_path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["id", "town", "speed", "steer", "throttle", "brake",
                             "lane_offset", "heading_err", "junction", "sun_alt", "cloudiness"])
        try:
            for town in [t.strip() for t in args.towns.split(",") if t.strip()]:
                print(f"== {town}")
                n = collect_town(client, town, args, writer, counter, rng)
                f.flush()
                print(f"== {town}: {n} frames, total {counter[0]}, {(time.time() - t0) / 60:.1f} min")
        except KeyboardInterrupt:
            print("Stopped by user.")
    print(f"Done: {counter[0]} frames in {args.out}")


if __name__ == "__main__":
    main()
