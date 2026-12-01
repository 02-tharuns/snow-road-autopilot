"""Step 1 (Windows, CARLA running): record a snowy drive for NVIDIA Alpamayo 2 Edge.

Our car (snow-trained model + Bezier lanes) drives the same route as the demo. Along the way we save:
  * every 0.5 s a "query" for Alpamayo: 22 snowy images from 6 cameras laid out like Alpamayo's camera rig
    (front wide, front tele, cross left/right, rear left/right) at the times it expects, plus 2 s of car poses;
  * every frame: the car's front camera (snowy), its pose, our lane centre, snow level -> for the comparison video.

    python -m alpamayo.record --model models\\snow --out C:\\Pulsemo\\alpamayo_rec

Then run alpamayo/run_alpamayo.py in WSL (step 2) and alpamayo/make_video.py (step 3).
"""
import argparse
import collections
import json
import os
import random

import carla
import cv2
import numpy as np

from control.controllers import PurePursuit, SpeedPID, curve_speed
from demo.run_demo import pick_spawn, snow_schedule
from lanes.birdseye import BirdsEye
from lanes.estimator import LaneEstimator
from sim import common as C
from sim.snow import SnowRenderer

FPS = 20
TICK_US = 1_000_000 // FPS
ALP_W, ALP_H = 576, 324          # 186,624 px: inside Alpamayo's front-camera pixel budget; others are downscaled by it
REAR_AXLE = -1.45                # metres behind the vehicle origin (Alpamayo poses follow the rear axle)

# Alpamayo camera id -> (name, CARLA mount (x fwd, y right, z up, yaw deg), field of view, frame offsets in seconds)
RIG = {
    0: ("cross_left_120", (1.2, -0.8, 1.5, -60.0), 120, (-1.0, -0.1, 0.0)),
    1: ("front_wide_120", (1.5, 0.0, 1.6, 0.0), 120, (-2.0, -1.0, -0.5, -0.1, 0.0)),
    2: ("cross_right_120", (1.2, 0.8, 1.5, 60.0), 120, (-1.0, -0.1, 0.0)),
    3: ("rear_left_70", (-0.6, -0.9, 1.4, -140.0), 70, (-1.0, -0.1, 0.0)),
    5: ("rear_right_70", (-0.6, 0.9, 1.4, 140.0), 70, (-1.0, -0.1, 0.0)),
    6: ("front_tele_30", (1.5, 0.0, 1.6, 0.0), 30, (-2.0, -1.0, -0.5, -0.1, 0.0)),
}
S = np.diag([1.0, -1.0, 1.0])     # CARLA (left-handed, y right) <-> right-handed (y left)


def rh_pose(transform):
    """CARLA transform -> right-handed (position (3,), rotation (3,3)) of the REAR AXLE, y = left."""
    m = np.array(transform.get_matrix())
    rot = S @ m[:3, :3] @ S
    pos = S @ m[:3, 3] + rot[:, 0] * REAR_AXLE
    return pos, rot


def ego_history(poses):
    """20 poses (oldest first) -> positions/rotations in the frame of the last pose (Alpamayo's convention)."""
    pos = np.array([p for p, _ in poses])
    rot = np.array([r for _, r in poses])
    inv = rot[-1].T
    local_xyz = (pos - pos[-1]) @ inv.T
    local_rot = np.einsum("ij,njk->nik", inv, rot)
    return local_xyz, local_rot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"models\snow")
    ap.add_argument("--out", default=r"C:\Pulsemo\alpamayo_rec")
    ap.add_argument("--town", default="Town04")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--speed", type=float, default=35.0)
    ap.add_argument("--snow-delay", type=float, default=8.0)
    ap.add_argument("--snow-ramp", type=float, default=25.0)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--query-every", type=float, default=0.5, help="seconds between Alpamayo queries")
    ap.add_argument("--nav-text", default="Continue straight")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    args = ap.parse_args()

    from perception.infer import LanePerception
    perception = LanePerception(args.model)
    os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "queries"), exist_ok=True)

    rng = random.Random(args.seed)
    client = C.connect(args.host, args.port, timeout=60.0)
    world = C.load_town(client, args.town)
    world_map = world.get_map()
    world.set_weather(carla.WeatherParameters(cloudiness=60, sun_altitude_angle=35, sun_azimuth_angle=120,
                                              fog_density=3, wetness=0, precipitation=0))
    K = C.intrinsics()
    bev = BirdsEye(K, cam_xyz=(C.FRONT_CAM.location.x, C.FRONT_CAM.location.y, C.FRONT_CAM.location.z),
                   pitch_deg=C.FRONT_CAM.rotation.pitch)
    estimator = LaneEstimator(bev)
    snow = SnowRenderer(tags=dict(road=C.TAG_ROAD, roadline=C.TAG_ROADLINE, sidewalk=C.TAG_SIDEWALK,
                                  terrain=C.TAG_TERRAIN, ground=C.TAG_GROUND), seed=args.seed)
    spawn = pick_spawn(world_map, world_map.get_spawn_points(), rng)

    history_ticks = int(2.0 * FPS)
    query_ticks = max(1, int(round(args.query_every * FPS)))
    buf = collections.deque(maxlen=history_ticks + 1)        # per tick: {cam_id: (rgb, tags)}, level
    poses = collections.deque(maxlen=history_ticks + 1)
    track = []
    actors = []
    with C.SyncMode(world, None, fps=FPS):
        try:
            vehicle = C.spawn_vehicle(world, spawn)
            actors.append(vehicle)
            front, q_front = C.spawn_camera(world, vehicle, C.FRONT_CAM, "rgb")
            front_sem, q_front_sem = C.spawn_camera(world, vehicle, C.FRONT_CAM, "semantic")
            actors += [front, front_sem]
            rig = {}
            for cid, (_, (x, y, z, yaw), fov, _) in RIG.items():
                tf = carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(pitch=-3.0 if cid in (1, 6) else 0.0, yaw=yaw))
                cam, q = C.spawn_camera(world, vehicle, tf, "rgb", ALP_W, ALP_H, fov)
                sem, qs = C.spawn_camera(world, vehicle, tf, "semantic", ALP_W, ALP_H, fov)
                rig[cid] = (q, qs)
                actors += [cam, sem]

            phys = vehicle.get_physics_control()
            pp = PurePursuit(max_steer_deg=max(w.max_steer_angle for w in phys.wheels) or 70.0)
            pid = SpeedPID()
            for _ in range(10):
                world.tick()

            n_ticks, steer_cmd, n_queries = int(args.duration * FPS), 0.0, 0
            for n in range(1, n_ticks + 1):
                frame = world.tick()
                t = n / FPS
                level = snow_schedule(t, 0.0, 1.0, args.snow_ramp, args.snow_delay)
                f_img = C.get_frame(q_front, frame)
                front_rgb, front_tags = C.to_bgr(f_img), C.to_tags(C.get_frame(q_front_sem, frame))
                cams = {cid: (C.to_bgr(C.get_frame(q, frame)), C.to_tags(C.get_frame(qs, frame)))
                        for cid, (q, qs) in rig.items()}
                buf.append((cams, level))
                poses.append(rh_pose(vehicle.get_transform()))

                # ---- our car drives (same pipeline as the demo)
                front_snowy = snow.apply(front_rgb, front_tags, level)
                cls_map, _ = perception.predict(front_snowy)
                lane = estimator.update(cls_map)
                speed = C.vehicle_speed(vehicle)
                s = pp.steer(lane["center"], speed)
                steer_cmd = 0.7 * steer_cmd + 0.3 * s if s is not None else 0.9 * steer_cmd
                target = args.speed / 3.6 * (1.0 - 0.4 * level)
                if lane["center"] is None:
                    target = min(target, 3.0)
                v_curve = curve_speed(lane["center"])                     # slow down BEFORE sharp bends
                if v_curve is not None:
                    target = min(target, v_curve)
                throttle, brake = pid.step(target, speed, 1.0 / FPS)
                vehicle.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=steer_cmd))

                # ---- per-frame record for the video
                pos, rot = poses[-1]
                cv2.imwrite(os.path.join(args.out, "frames", f"{n:05d}.jpg"), front_snowy, [cv2.IMWRITE_JPEG_QUALITY, 90])
                track.append(dict(tick=n, t=t, snow=level, speed=speed, pos=pos.tolist(), rot=rot.tolist(),
                                  ours=None if lane["center"] is None else lane["center"].tolist(),
                                  source=lane["source"]))

                # ---- Alpamayo query: 22 images at the expected offsets + 20 poses
                if n > history_ticks and n % query_ticks == 0:
                    qdir = os.path.join(args.out, "queries", f"{n:05d}")
                    os.makedirs(qdir, exist_ok=True)
                    images = []
                    for cid, (name, _, _, offsets) in RIG.items():
                        for off in offsets:
                            k = len(buf) - 1 + int(round(off * FPS))       # index into the buffer
                            rgb, tags = buf[k][0][cid]
                            img = snow.apply(rgb, tags, buf[k][1])
                            fname = f"cam{cid}_{int(round(off * 1000)):+05d}ms.jpg"
                            cv2.imwrite(os.path.join(qdir, fname), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                            ts = (n + int(round(off * FPS))) * TICK_US
                            images.append(dict(camera=cid, file=fname, timestamp_us=ts))
                    hist_poses = [poses[len(poses) - 1 - 2 * i] for i in range(19, -1, -1)]  # 0.1 s apart
                    xyz, hrot = ego_history(hist_poses)
                    json.dump(dict(tick=n, t0_us=n * TICK_US, nav_text=args.nav_text, images=images,
                                   ego_history_xyz=xyz.tolist(), ego_history_rot=hrot.tolist(), snow=level),
                              open(os.path.join(qdir, "query.json"), "w"))
                    n_queries += 1
                if n % 100 == 0:
                    print(f"  t = {t:5.1f} s  snow {level:.2f}  queries saved: {n_queries}")

            json.dump(dict(fps=FPS, rear_axle=REAR_AXLE, frames=track,
                           cam=dict(xyz=[C.FRONT_CAM.location.x, C.FRONT_CAM.location.y, C.FRONT_CAM.location.z],
                                    pitch=C.FRONT_CAM.rotation.pitch)),
                      open(os.path.join(args.out, "track.json"), "w"))
            print(f"done: {n_queries} Alpamayo queries and {len(track)} video frames in {args.out}")
        finally:
            C.destroy(actors)


if __name__ == "__main__":
    main()
