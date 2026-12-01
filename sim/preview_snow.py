"""Live preview of the snow effect while a car drives on autopilot.

Run from the snowdrive folder, with CARLA running:
    python -m sim.preview_snow --town Town04

Window layout:  [front camera, original | front camera, snowy]
                [chase camera, snowy    | training label     ]
Controls: slider "snow %" | keys 1-4 = clear/light/medium/heavy | s = screenshot | q / Esc = quit
"""
import argparse
import os
import random
import time

import cv2
import numpy as np

from sim import common as C
from sim.snow import PRESETS, SnowRenderer

WIN = "SnowDrive preview"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8000)
    ap.add_argument("--town", default="Town04")
    ap.add_argument("--snow", type=float, default=0.8, help="starting snow level 0..1")
    args = ap.parse_args()

    client = C.connect(args.host, args.port)
    world = C.load_town(client, args.town)
    world.set_weather(C.random_weather(random.Random(1)))
    tm = client.get_trafficmanager(args.tm_port)
    world_map = world.get_map()
    K = C.intrinsics()
    snow = SnowRenderer(tags=dict(road=C.TAG_ROAD, roadline=C.TAG_ROADLINE, sidewalk=C.TAG_SIDEWALK,
                                  terrain=C.TAG_TERRAIN, ground=C.TAG_GROUND))

    actors = []
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("snow %", WIN, int(args.snow * 100), 100, lambda v: None)
    os.makedirs("screenshots", exist_ok=True)

    with C.SyncMode(world, tm, fps=20):
        try:
            vehicle = C.spawn_vehicle(world)
            actors.append(vehicle)
            front, q_front = C.spawn_camera(world, vehicle, C.FRONT_CAM, "rgb")
            front_sem, q_front_sem = C.spawn_camera(world, vehicle, C.FRONT_CAM, "semantic")
            chase, q_chase = C.spawn_camera(world, vehicle, C.CHASE_CAM, "rgb")
            chase_sem, q_chase_sem = C.spawn_camera(world, vehicle, C.CHASE_CAM, "semantic")
            actors += [front, front_sem, chase, chase_sem]

            vehicle.set_autopilot(True, tm.get_port())
            tm.ignore_lights_percentage(vehicle, 100)
            tm.auto_lane_change(vehicle, False)

            t_last = time.time()
            while True:
                frame = world.tick()
                front_img = C.get_frame(q_front, frame)
                rgb = C.to_bgr(front_img)
                tags = C.to_tags(C.get_frame(q_front_sem, frame))
                chase_rgb = C.to_bgr(C.get_frame(q_chase, frame))
                chase_tags = C.to_tags(C.get_frame(q_chase_sem, frame))
                front_img_transform = front_img.transform  # camera pose at exactly this frame

                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break  # window closed with the X button
                level = cv2.getTrackbarPos("snow %", WIN) / 100.0
                snowy = snow.apply(rgb, tags, level)
                chase_snowy = snow.apply(chase_rgb, chase_tags, level)

                ego, junction = C.ego_lane_mask(world_map, vehicle.get_location(), front_img_transform, K)
                label_viz = C.colorize_label(C.build_label(tags, ego))

                fps = 1.0 / max(time.time() - t_last, 1e-6)
                t_last = time.time()
                txt = f"snow {level:.2f} | {C.vehicle_speed(vehicle) * 3.6:4.1f} km/h | {fps:4.1f} fps"
                if junction:
                    txt += " | junction ahead"
                cv2.putText(snowy, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                grid = np.vstack([np.hstack([rgb, snowy]), np.hstack([chase_snowy, label_viz])])
                cv2.imshow(WIN, grid)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key in map(ord, "1234"):
                    preset = list(PRESETS.values())["1234".index(chr(key))]
                    cv2.setTrackbarPos("snow %", WIN, int(preset * 100))
                if key == ord("s"):
                    path = os.path.join("screenshots", f"snow_{int(time.time())}.png")
                    cv2.imwrite(path, grid)
                    print("saved", path)
        finally:
            C.destroy(actors)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
