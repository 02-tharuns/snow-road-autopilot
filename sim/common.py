"""Shared CARLA helpers: connection, synchronous mode, sensors, image conversion, projection, ego-lane labels.

Written for CARLA 0.9.15 (Python 3.10, `pip install carla==0.9.15`).
"""
import math
import queue
import random

import cv2
import numpy as np
import carla

# ---------------------------------------------------------------- camera setup
IMG_W, IMG_H, FOV = 640, 360, 90.0
FRONT_CAM = carla.Transform(carla.Location(x=1.5, z=1.6), carla.Rotation(pitch=-8.0))
CHASE_CAM = carla.Transform(carla.Location(x=-6.5, z=2.8), carla.Rotation(pitch=-12.0))
VEHICLE_BP = "vehicle.tesla.model3"


# ---------------------------------------------------------------- semantic tags
def _tag(name, default):
    """Look up a semantic tag id from carla.CityObjectLabel, with a fallback for safety."""
    try:
        return int(getattr(carla.CityObjectLabel, name))
    except Exception:
        return default


TAG_ROAD = _tag("Roads", 1)
TAG_ROADLINE = _tag("RoadLines", 24)
TAG_SIDEWALK = _tag("Sidewalks", 2)
TAG_TERRAIN = _tag("Terrain", 10)
TAG_GROUND = _tag("Ground", 25)

# Training label classes (what the vision model learns to predict)
CLS_BACKGROUND, CLS_ROAD, CLS_EGO_LANE, CLS_LANE_MARKING = 0, 1, 2, 3
NUM_CLASSES = 4
CLASS_COLORS = np.array(  # BGR, for visualisation
    [[0, 0, 0], [128, 64, 128], [0, 200, 0], [0, 255, 255], [0, 140, 255]], dtype=np.uint8
)


# ---------------------------------------------------------------- connection
def connect(host="localhost", port=2000, timeout=30.0):
    client = carla.Client(host, port)
    client.set_timeout(timeout)
    return client


def load_town(client, town):
    """Load `town` unless it is already the current map (map names look like 'Carla/Maps/Town10HD_Opt')."""
    world = client.get_world()
    if town and town not in world.get_map().name:
        print(f"Loading {town} ...")
        world = client.load_world(town)
    return world


class SyncMode:
    """Context manager: the simulation only advances when we call world.tick().

    Always restores asynchronous mode on exit, otherwise CARLA appears frozen afterwards.
    """

    def __init__(self, world, traffic_manager=None, fps=20):
        self.world, self.tm, self.fps = world, traffic_manager, fps
        self._orig = None

    def __enter__(self):
        self._orig = self.world.get_settings()
        s = self.world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = 1.0 / self.fps
        self.world.apply_settings(s)
        if self.tm is not None:
            self.tm.set_synchronous_mode(True)
        return self

    def __exit__(self, *exc):
        if self.tm is not None:
            self.tm.set_synchronous_mode(False)
        self.world.apply_settings(self._orig)
        return False


# ---------------------------------------------------------------- actors & sensors
def spawn_vehicle(world, spawn_point=None, bp_name=VEHICLE_BP):
    bp = world.get_blueprint_library().find(bp_name)
    bp.set_attribute("role_name", "hero")
    points = world.get_map().get_spawn_points()
    candidates = [spawn_point] if spawn_point is not None else random.sample(points, len(points))
    for sp in candidates:
        vehicle = world.try_spawn_actor(bp, sp)
        if vehicle is not None:
            return vehicle
    raise RuntimeError("Could not spawn the vehicle (all spawn points blocked?)")


def spawn_camera(world, parent, transform, kind="rgb", w=IMG_W, h=IMG_H, fov=FOV):
    """kind: 'rgb' or 'semantic'. Returns (camera_actor, queue_of_images)."""
    name = {"rgb": "sensor.camera.rgb", "semantic": "sensor.camera.semantic_segmentation"}[kind]
    bp = world.get_blueprint_library().find(name)
    bp.set_attribute("image_size_x", str(w))
    bp.set_attribute("image_size_y", str(h))
    bp.set_attribute("fov", str(fov))
    if bp.has_attribute("sensor_tick"):
        bp.set_attribute("sensor_tick", "0.0")
    cam = world.spawn_actor(bp, transform, attach_to=parent)
    q = queue.Queue()
    cam.listen(q.put)
    return cam, q


def get_frame(q, frame, timeout=10.0):
    """Return the sensor output for simulation `frame`, discarding stale ones."""
    while True:
        data = q.get(timeout=timeout)
        if data.frame >= frame:
            return data


def destroy(actors):
    for a in actors:
        try:
            if hasattr(a, "stop") and a.is_listening:
                a.stop()
            a.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------- image conversion
def to_bgr(image):
    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
    return arr[:, :, :3].copy()  # BGRA -> BGR


def to_tags(image):
    """Semantic camera: the class tag is stored in the red channel."""
    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
    return arr[:, :, 2].copy()


# ---------------------------------------------------------------- projection
def intrinsics(w=IMG_W, h=IMG_H, fov=FOV):
    f = w / (2.0 * math.tan(math.radians(fov) / 2.0))
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])


def project(points_world, cam_transform, K):
    """Project Nx3 world points into the image. Returns (Nx2 pixel coords, N bool in-front mask)."""
    if len(points_world) == 0:
        return np.zeros((0, 2)), np.zeros(0, dtype=bool)
    w2c = np.array(cam_transform.get_inverse_matrix())
    pts = np.c_[points_world, np.ones(len(points_world))].T  # 4xN
    pc = w2c @ pts  # UE camera frame: x forward, y right, z up
    std = np.stack([pc[1], -pc[2], pc[0]])  # standard camera: x right, y down, z forward
    in_front = std[2] > 0.5
    uv = K @ std
    uv = uv[:2] / np.maximum(uv[2], 1e-6)
    return uv.T, in_front


# ---------------------------------------------------------------- ego lane
def ego_lane_boundaries(world_map, location, max_dist=40.0, step=1.0, details=False):
    """Walk forward along the vehicle's lane. Returns (left Nx3, right Nx3, junction_ahead: bool).

    With details=True the third value is a dict: junction (a junction lies ahead), branching (the lane splits,
    so the label would be ambiguous) and turn_deg (largest heading change of the lane ahead, in degrees)."""
    wp = world_map.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Driving)
    left, right, junction, branching = [], [], False, False
    yaw0 = wp.transform.rotation.yaw if wp is not None else 0.0
    turn = 0.0
    dist = 0.0
    while wp is not None and dist <= max_dist:
        junction |= wp.is_junction
        t = wp.transform
        turn = max(turn, abs((t.rotation.yaw - yaw0 + 180) % 360 - 180))
        loc, rv, hw = t.location, t.get_right_vector(), wp.lane_width / 2.0
        left.append([loc.x - rv.x * hw, loc.y - rv.y * hw, loc.z])
        right.append([loc.x + rv.x * hw, loc.y + rv.y * hw, loc.z])
        nxt = wp.next(step)
        if not nxt:
            break
        branching |= len(nxt) > 1
        yaw = t.rotation.yaw
        wp = min(nxt, key=lambda n: abs((n.transform.rotation.yaw - yaw + 180) % 360 - 180))
        dist += step
    if details:
        return np.array(left), np.array(right), dict(junction=junction, branching=branching, turn_deg=turn)
    return np.array(left), np.array(right), junction


def ego_lane_mask(world_map, vehicle_location, cam_transform, K, w=IMG_W, h=IMG_H, details=False):
    """Binary mask of the ego lane (where the car should drive) in the camera image.
    Returns (mask, junction_ahead) or, with details=True, (mask, info dict - see ego_lane_boundaries)."""
    left, right, junction = ego_lane_boundaries(world_map, vehicle_location, details=details)
    mask = np.zeros((h, w), dtype=np.uint8)
    if len(left) < 2:
        return mask, junction
    luv, lok = project(left, cam_transform, K)
    ruv, rok = project(right, cam_transform, K)
    ok = lok & rok
    if ok.sum() < 2:
        return mask, junction
    poly = np.vstack([luv[ok], ruv[ok][::-1]])
    poly = np.clip(poly, -5000, 5000).astype(np.int32)
    cv2.fillPoly(mask, [poly], 1)
    return mask, junction


ROADSIDE_TAGS = np.array([2, 4, 5, 6, 7, 8, 9, 10, 20, 25, 28], dtype=np.uint8)   # same as perception/dataset.py
CLS_ROADSIDE = 4


def build_label(tags, ego_mask, roadside=False):
    """Combine semantic tags + ego-lane polygon into the training label (see CLS_* constants).

    Lane markings are labelled where they really are, even if snow later hides them in the image.
    roadside=True also marks guardrails, poles, signs, fences, walls, sidewalks, terrain as class 4.
    """
    label = np.zeros(tags.shape, dtype=np.uint8)
    if roadside:
        label[np.isin(tags, ROADSIDE_TAGS)] = CLS_ROADSIDE
    roadish = (tags == TAG_ROAD) | (tags == TAG_ROADLINE)
    label[roadish] = CLS_ROAD
    label[roadish & (ego_mask > 0)] = CLS_EGO_LANE
    label[tags == TAG_ROADLINE] = CLS_LANE_MARKING
    return label


def colorize_label(label):
    return CLASS_COLORS[label]


# ---------------------------------------------------------------- weather
def random_weather(rng=random):
    """Daylight, dry-to-damp weather. Snow is added on the image, not by CARLA."""
    return carla.WeatherParameters(
        cloudiness=rng.uniform(0, 90),
        precipitation=0.0,
        precipitation_deposits=0.0,
        wind_intensity=rng.uniform(0, 30),
        sun_azimuth_angle=rng.uniform(0, 360),
        sun_altitude_angle=rng.uniform(15, 75),
        fog_density=rng.uniform(0, 10),
        wetness=rng.uniform(0, 30),
    )


def vehicle_speed(vehicle):
    v = vehicle.get_velocity()
    return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
