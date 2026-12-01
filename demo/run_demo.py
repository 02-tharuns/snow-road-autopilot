"""Closed-loop demo: the car drives itself while the road gets covered in snow.

Run from the snowdrive folder, with CARLA running:
    python -m demo.run_demo --model gt                --label "Ground truth (test)"
    python -m demo.run_demo --model models\\baseline  --label "Baseline (clear-trained)"
    python -m demo.run_demo --model models\\snow      --label "Ours (snow-trained + Bezier)"

--model gt uses the perfect simulator labels instead of the AI: use it to test steering before
the models are trained. Runs with the same --seed use the same start point, weather and snow schedule.
Each run writes a video (default demo_<label>.mp4). Keys: q / Esc = stop early.

Junctions: the car follows a navigation route (--route straight | random | left | right | "left,straight,..." | none)
from the road map through junctions, like a car following its GPS, and steers by camera + AI everywhere else.
"""
import argparse
import math
import os
import random
import re
import time

import carla
import cv2
import numpy as np

from control.controllers import PurePursuit, SpeedPID, curve_speed
from lanes.birdseye import BirdsEye
from lanes.estimator import LaneEstimator, _resample
from sim import common as C
from sim.route import Route, TurnChooser
from sim.snow import SnowRenderer

FPS = 20
BEV_COLORS = np.array([[40, 40, 40], [128, 64, 128], [0, 200, 0], [0, 255, 255], [0, 140, 255]], np.uint8)


# ------------------------------------------------------------------ helpers
def pick_spawn(world_map, spawn_points, rng, clear_dist=250.0):
    """A spawn point with a long stretch of road ahead and no junctions."""
    good = []
    for sp in spawn_points:
        wp = world_map.get_waypoint(sp.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        d, ok = 0.0, True
        while d < clear_dist:
            if wp is None or wp.is_junction:
                ok = False
                break
            nxt = wp.next(5.0)
            if not nxt:
                ok = False
                break
            wp = nxt[0]
            d += 5.0
        if ok:
            good.append(sp)
    print(f"{len(good)} spawn points with {clear_dist:.0f} m of road and no junction ahead")
    return rng.choice(good) if good else rng.choice(spawn_points)


def snow_schedule(t, start, end, ramp, delay):
    if t < delay:
        return start
    return start + (end - start) * min(1.0, (t - delay) / max(ramp, 1e-6))


WIN = "SnowDrive demo"
KEYS_HELP = "keys: drag Snow % or +/- = snow   o = AI overlay   p = pause   q = quit"


class LiveControls:
    """Live window with a snow slider and keyboard controls.

    The slider follows the automatic snow schedule until the user moves it (or presses +/-); from then on the
    user controls the snow level. o = AI overlay on/off, p = pause, q / Esc / closing the window = stop."""

    def __init__(self, show):
        self.show = show
        self.manual = False
        self.overlay = True
        self.level = 0.0
        self._last_set = -1
        if show:
            cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
            cv2.createTrackbar("Snow %", WIN, 0, 100, lambda v: None)

    def _open(self):
        try:
            return cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

    def snow_level(self, scheduled):
        """Snow level for this frame: the schedule, or the user's slider value once they have touched it."""
        if self.show and self._open():
            pos = cv2.getTrackbarPos("Snow %", WIN)
            if self._last_set >= 0 and pos != self._last_set:
                self.manual = True
            if self.manual:
                self.level = pos / 100.0
            else:
                self.level = scheduled
                self._set(int(round(scheduled * 100)))
        else:
            self.level = self.level if self.manual else scheduled
        return self.level

    def _set(self, pos):
        pos = int(np.clip(pos, 0, 100))
        if pos != self._last_set:
            cv2.setTrackbarPos("Snow %", WIN, pos)
            self._last_set = pos

    def show_frame(self, canvas):
        """Show the frame and handle keys. Returns False when the user wants to stop."""
        if not self.show:
            return True
        if not self._open():
            return False
        cv2.imshow(WIN, canvas)
        paused = False
        while True:
            k = cv2.waitKey(30 if paused else 1) & 0xFF
            if k in (ord("q"), 27) or not self._open():
                return False
            if k in (ord("+"), ord("=")):
                self.manual = True
                self._set(cv2.getTrackbarPos("Snow %", WIN) + 10)
            elif k in (ord("-"), ord("_")):
                self.manual = True
                self._set(cv2.getTrackbarPos("Snow %", WIN) - 10)
            elif k == ord("o"):
                self.overlay = not self.overlay
            elif k == ord("p"):
                paused = not paused
                if paused:
                    shown = canvas.copy()
                    text(shown, "PAUSED - press p to continue", (420, 370), 1.0, (0, 220, 255), 2)
                    cv2.imshow(WIN, shown)
            if not paused:
                return True


def draw_bev(bev, lane, pp_target, mode="ego"):
    cls = lane["bev_cls"]
    if mode == "markings":                     # conventional car ignores the lane area: show it as plain road
        cls = np.where(cls == 2, 1, cls)
    img = BEV_COLORS[cls]
    img = cv2.resize(img, (img.shape[1] * 3, img.shape[0] * 3), interpolation=cv2.INTER_NEAREST)

    def poly(pts, color, th=2):
        if pts is None or len(pts) < 2:
            return
        px = (bev.to_pixels(pts) * 3).astype(np.int32)
        cv2.polylines(img, [px], False, color, th, cv2.LINE_AA)

    poly(lane["left"], (255, 150, 0))
    poly(lane["right"], (255, 150, 0))
    poly(lane["center"], (0, 0, 255), 3)
    if pp_target is not None:
        c, r = (bev.to_pixels([pp_target])[0] * 3).astype(int)
        cv2.circle(img, (c, r), 7, (0, 255, 255), -1)
    h, w = img.shape[:2]                                    # car marker at the bottom centre
    cv2.rectangle(img, (w // 2 - 9, h - 18), (w // 2 + 9, h), (255, 255, 255), -1)
    return img


def overlay_front(front, cls_map, bev, center, mode="ego"):
    """Show only what the car actually steers by: ego lane + markings (ours) or markings only (conventional)."""
    over = front.copy()
    color = np.zeros_like(front)
    if mode == "markings":
        m = cv2.dilate((cls_map == 3).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        color[m] = (0, 255, 255)
        over[m] = cv2.addWeighted(front, 0.2, color, 0.8, 0)[m]
    else:
        color[cls_map == 2] = (0, 200, 0)
        color[cls_map == 3] = (0, 255, 255)
        color[cls_map == 4] = (0, 140, 255)                    # roadside objects (orange)
        m = (cls_map == 2) | (cls_map == 3) | (cls_map == 4)
        over[m] = cv2.addWeighted(front, 0.55, color, 0.45, 0)[m]
    if center is not None and len(center) > 1:
        u, v, ok = bev.ground_to_image(center[:, 0], center[:, 1])
        pts = np.stack([u[ok], v[ok]], 1).astype(np.int32)
        cv2.polylines(over, [pts], False, (0, 0, 255), 3, cv2.LINE_AA)
    return over


def text(img, s, org, scale=0.7, color=(255, 255, 255), th=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model folder, or 'gt' for simulator labels")
    ap.add_argument("--label", default=None, help="name shown in the video")
    ap.add_argument("--lanes", choices=["ego", "markings"], default="ego",
                    help="'ego' = our method (ego lane + road edges, Bezier); "
                         "'markings' = conventional lane keeping that follows painted lines only")
    ap.add_argument("--town", default="Town04")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--spawn", type=int, default=-1, help="spawn point index (-1 = automatic)")
    ap.add_argument("--clear-dist", type=float, default=250.0,
                    help="metres of junction-free road needed ahead of the start point (lower for small towns)")
    ap.add_argument("--speed", type=float, default=35.0, help="cruise speed in clear weather, km/h")
    ap.add_argument("--snow-start", type=float, default=0.0)
    ap.add_argument("--snow-end", type=float, default=1.0)
    ap.add_argument("--snow-delay", type=float, default=8.0, help="seconds of clear road first")
    ap.add_argument("--snow-ramp", type=float, default=25.0, help="seconds to go from start to end level")
    ap.add_argument("--duration", type=float, default=75.0, help="simulated seconds")
    ap.add_argument("--video", default=None)
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--steer-smooth", type=float, default=0.5,
                    help="steering smoothing 0..1 (share of the old command kept each step; was 0.7)")
    ap.add_argument("--lane-smooth", type=float, default=0.35,
                    help="lane-centre smoothing over time 0..1 (share of the old estimate kept; was 0.5)")
    ap.add_argument("--a-lat", type=float, default=1.0,
                    help="allowed sideways acceleration in bends, m/s^2 (lower = slower in bends; was 1.5)")
    ap.add_argument("--route", default="auto",
                    help="what to do at junctions: straight, random, left, right, a list like 'left,straight', "
                         "or none (camera only, no navigation at junctions). auto (default): straight for our car, "
                         "none for the conventional car (--lanes markings)")
    ap.add_argument("--nav-enter", type=float, default=10.0,
                    help="start following the navigation route this many m before a junction")
    ap.add_argument("--junction-speed", type=float, default=15.0, help="speed limit inside junctions, km/h")
    ap.add_argument("--keep-right", type=float, default=0.7,
                    help="ignore the AI own lane when it is this many m left of the remembered lane position")
    args = ap.parse_args()
    if args.route == "auto":            # the conventional car is a classic lane-keeping system: camera only
        args.route = "none" if args.lanes == "markings" else "straight"

    label = args.label or ("Ground truth" if args.model == "gt" else os.path.basename(args.model.rstrip("\\/")))
    video_path = args.video or "demo_" + re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_").lower() + ".mp4"
    rng = random.Random(args.seed)
    print("lane logic: edge memory v2 (left + right road edge)")
    if not args.no_show:
        print(KEYS_HELP)

    perception = None
    if args.model != "gt":
        from perception.infer import LanePerception
        perception = LanePerception(args.model)

    client = C.connect(args.host, args.port, timeout=60.0)
    world = C.load_town(client, args.town)
    world_map = world.get_map()
    world.set_weather(carla.WeatherParameters(cloudiness=60, sun_altitude_angle=35, sun_azimuth_angle=120,
                                              fog_density=3, wetness=0, precipitation=0))
    K = C.intrinsics()
    bev = BirdsEye(K, cam_xyz=(C.FRONT_CAM.location.x, C.FRONT_CAM.location.y, C.FRONT_CAM.location.z),
                   pitch_deg=C.FRONT_CAM.rotation.pitch)
    estimator = LaneEstimator(bev, mode=args.lanes, smooth=args.lane_smooth, keep_right_m=args.keep_right)
    snow = SnowRenderer(tags=dict(road=C.TAG_ROAD, roadline=C.TAG_ROADLINE, sidewalk=C.TAG_SIDEWALK,
                                  terrain=C.TAG_TERRAIN, ground=C.TAG_GROUND), seed=args.seed)
    spawn_points = world_map.get_spawn_points()
    spawn = spawn_points[args.spawn] if args.spawn >= 0 else pick_spawn(world_map, spawn_points, rng, args.clear_dist)

    actors, writer = [], None
    with C.SyncMode(world, None, fps=FPS):
        try:
            vehicle = C.spawn_vehicle(world, spawn)
            actors.append(vehicle)
            front, q_front = C.spawn_camera(world, vehicle, C.FRONT_CAM, "rgb")
            front_sem, q_front_sem = C.spawn_camera(world, vehicle, C.FRONT_CAM, "semantic")
            chase, q_chase = C.spawn_camera(world, vehicle, C.CHASE_CAM, "rgb")
            chase_sem, q_chase_sem = C.spawn_camera(world, vehicle, C.CHASE_CAM, "semantic")
            actors += [front, front_sem, chase, chase_sem]
            collisions = []
            col_bp = world.get_blueprint_library().find("sensor.other.collision")
            col = world.spawn_actor(col_bp, carla.Transform(), attach_to=vehicle)
            col.listen(lambda e: collisions.append(e.frame))
            actors.append(col)

            phys = vehicle.get_physics_control()
            max_steer = max(w.max_steer_angle for w in phys.wheels) or 70.0
            pp = PurePursuit(max_steer_deg=max_steer)
            pid = SpeedPID()

            for _ in range(10):
                world.tick()
            start_wp = world_map.get_waypoint(vehicle.get_location(), project_to_road=True,
                                              lane_type=carla.LaneType.Driving)
            route = Route(start_wp, length=args.duration * args.speed / 3.6 + 150,
                          chooser=TurnChooser(args.route, seed=args.seed + 1000))
            print(f"route: {len(route)} m, {len(route.turns)} junction(s)"
                  + (": " + ", ".join(k for _, k, _ in route.turns) if route.turns else "")
                  + ("  (navigation OFF: camera only)" if args.route == "none" else ""))
            was_nav = False
            writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (1280, 720))

            live = LiveControls(show=not args.no_show)
            n, dist, clean_dist, departed_at, off_time, steer_cmd = 0, 0.0, 0.0, None, 0.0, 0.0
            status = "IN LANE"
            t_wall = time.time()
            while n < args.duration * FPS:
                frame = world.tick()
                n += 1
                t = n / FPS
                f_img = C.get_frame(q_front, frame)
                front_rgb, front_tags = C.to_bgr(f_img), C.to_tags(C.get_frame(q_front_sem, frame))
                chase_rgb, chase_tags = C.to_bgr(C.get_frame(q_chase, frame)), C.to_tags(C.get_frame(q_chase_sem, frame))

                level = live.snow_level(snow_schedule(t, args.snow_start, args.snow_end, args.snow_ramp, args.snow_delay))
                front_snowy = snow.apply(front_rgb, front_tags, level)
                chase_snowy = snow.apply(chase_rgb, chase_tags, level)

                # ---- perception
                if perception is None:
                    ego, _ = C.ego_lane_mask(world_map, vehicle.get_location(), f_img.transform, K)
                    cls_map = C.build_label(front_tags, ego, roadside=True)
                else:
                    cls_map, _ = perception.predict(front_snowy)
                lane = estimator.update(cls_map)

                # ---- navigation: the route (road map, like GPS) takes over through junctions
                tf = vehicle.get_transform()
                route.update(tf.location.x, tf.location.y)
                in_nav, dist_j, _ = route.junction_state(enter=args.nav_enter)
                if args.route == "none":                          # camera only: no navigation help
                    in_nav, dist_j = False, float("inf")
                nxt_turn = route.next_turn()
                if in_nav:
                    path = route.local_path(tf.location.x, tf.location.y, tf.rotation.yaw)
                    turn_txt = nxt_turn[0] if nxt_turn else "straight"
                    lane = dict(lane, center=path, left=None, right=None, source=f"navigation route: {turn_txt} (junction)")
                    was_nav = True
                else:
                    if was_nav:                                   # new road after the junction: start fresh
                        estimator.center = _resample(route.local_path(tf.location.x, tf.location.y, tf.rotation.yaw))
                        estimator.mem_l = estimator.mem_r = None
                        estimator.lost = 0
                        was_nav = False
                    if lane["center"] is not None and dist_j < 30.0:   # don't look past the coming junction
                        c = lane["center"]
                        sarc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
                        keep = sarc <= dist_j + 2.0
                        if keep.sum() >= 4:
                            lane = dict(lane, center=c[keep])

                # ---- control
                speed = C.vehicle_speed(vehicle)
                s = pp.steer(lane["center"], speed)
                steer_cmd = args.steer_smooth * steer_cmd + (1 - args.steer_smooth) * s if s is not None else 0.9 * steer_cmd
                target = args.speed / 3.6 * (1.0 - 0.4 * level)
                if lane["center"] is None or lane["source"].startswith("lost"):
                    target = min(target, 3.0)
                if in_nav:
                    target = min(target, args.junction_speed / 3.6)
                v_curve = curve_speed(lane["center"], a_lat=args.a_lat)                     # slow down BEFORE sharp bends
                if v_curve is not None:
                    target = min(target, v_curve)
                throttle, brake = pid.step(target, speed, 1.0 / FPS)
                vehicle.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=steer_cmd))

                # ---- ground-truth scoring (not used for driving)
                offset, lane_w = route.offset(tf.location.x, tf.location.y)
                dist += speed / FPS
                in_lane = abs(offset) < lane_w / 2 - 0.4
                if in_lane:
                    off_time = 0.0
                    if departed_at is None:
                        clean_dist = dist
                else:
                    off_time += 1.0 / FPS
                    if departed_at is None and off_time > 0.5:
                        departed_at = t
                status = "IN LANE" if in_lane else "LEFT THE LANE"
                if collisions:
                    status = "COLLISION"

                # ---- render 1280x720
                ai_view = overlay_front(front_snowy, cls_map, bev, lane["center"], args.lanes) if live.overlay                     else front_snowy
                top = np.hstack([chase_snowy, ai_view])
                bev_img = draw_bev(bev, lane, pp.target, args.lanes)
                bev_img = cv2.resize(bev_img, (int(bev_img.shape[1] * 360 / bev_img.shape[0]), 360))
                panel = np.full((360, 1280 - bev_img.shape[1], 3), 25, np.uint8)
                canvas = np.vstack([top, np.hstack([bev_img, panel])])
                x0 = bev_img.shape[1] + 25
                text(canvas, label, (x0, 410), 1.0, (0, 220, 255), 2)
                if nxt_turn is not None and args.route != "none":
                    kind, dturn = nxt_turn
                    nav_txt = f"GPS: {kind.upper()} now" if in_nav else f"GPS: next junction {kind} in {dturn:.0f} m"
                    text(canvas, nav_txt, (1280 - 330, 410), 0.6, (255, 200, 120), 2)
                text(canvas, f"Snow level: {level * 100:3.0f}%" + (" (manual)" if live.manual else ""), (x0, 455))
                bx = x0 + (370 if live.manual else 260)
                cv2.rectangle(canvas, (bx, 440), (bx + 300, 458), (90, 90, 90), -1)
                cv2.rectangle(canvas, (bx, 440), (bx + int(300 * level), 458), (255, 255, 255), -1)
                text(canvas, f"Speed: {speed * 3.6:4.1f} km/h   Steering: {steer_cmd:+.2f}", (x0, 495))
                text(canvas, f"Lane found from: {lane['source']}", (x0, 535))
                if "mem" in lane:
                    ml, mr = lane["mem"]
                    fmt = lambda v: "--" if v is None else f"{v:.1f} m"
                    text(canvas, f"edge memory: left {fmt(ml)} / right {fmt(mr)}   {lane.get('why', '')}",
                         (x0, 553), 0.45, (170, 170, 170), 1)
                text(canvas, f"Distance driven: {dist:6.0f} m", (x0, 575))
                text(canvas, f"Distance without leaving lane: {clean_dist:6.0f} m", (x0, 615))
                text(canvas, f"Offset from starting lane centre: {offset:+.2f} m", (x0, 655))
                text(canvas, status, (x0, 700), 1.0,
                     (0, 220, 0) if status == "IN LANE" else (0, 0, 255), 3)
                text(canvas, "chase camera", (10, 25), 0.6)
                if not live.overlay:
                    text(canvas, "car's camera (what the AI sees)", (650, 25), 0.6)
                elif args.lanes == "markings":
                    text(canvas, "car's camera + AI lane markings (yellow) + path (red)", (650, 25), 0.6)
                else:
                    text(canvas, "car's camera + AI: lane (green), roadside (orange), path (red)", (650, 25), 0.6)
                text(canvas, "top-down: markings" if args.lanes == "markings" else "top-down: Bezier lane", (10, 385), 0.6)
                writer.write(canvas)
                if not args.no_show:
                    text(canvas, KEYS_HELP, (x0, 718), 0.42, (150, 150, 150), 1)   # live window only, not in video

                if not live.show_frame(canvas):
                    print("stopped by user")
                    break
                if route.finished():
                    print("end of the planned route")
                    break
                if collisions or (departed_at is not None and off_time > 4.0):
                    for _ in range(FPS * 2):                       # show the failure for 2 more seconds
                        writer.write(canvas)
                    break

            print(f"\n{label}: drove {dist:.0f} m in {t:.0f} s, {clean_dist:.0f} m without leaving the lane"
                  + ("" if departed_at is None else f", left the lane at t = {departed_at:.1f} s")
                  + (", COLLISION" if collisions else ""))
            print(f"video saved: {os.path.abspath(video_path)}  (wall time {time.time() - t_wall:.0f} s)")
        finally:
            if writer is not None:
                writer.release()
            C.destroy(actors)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
