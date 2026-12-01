"""Bird's-eye view (inverse perspective mapping) for the front camera, assuming a flat road.

Vehicle frame used everywhere in lanes/ and control/:
    x = metres forward from the vehicle origin, y = metres to the RIGHT.
"""
import math

import cv2
import numpy as np


class BirdsEye:
    def __init__(self, K, cam_xyz=(1.5, 0.0, 1.6), pitch_deg=-8.0,
                 x_range=(3.0, 30.0), y_range=(-15.0, 15.0), res=0.1):
        self.K = K
        self.cam = np.array(cam_xyz, dtype=np.float64)
        th = math.radians(pitch_deg)
        self.fwd = np.array([math.cos(th), 0.0, math.sin(th)])     # camera forward (UE: pitch<0 = down)
        self.up = np.array([-math.sin(th), 0.0, math.cos(th)])     # camera up
        self.res = res
        self.xs = np.arange(x_range[1], x_range[0], -res)          # rows: far (top) -> near (bottom)
        self.ys = np.arange(y_range[0], y_range[1], res)           # cols: left -> right
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        u, v, _ = self.ground_to_image(X, Y)
        self.map_x, self.map_y = u.astype(np.float32), v.astype(np.float32)
        w_img, h_img = 2 * K[0, 2], 2 * K[1, 2]
        self.visible = (u >= 0) & (u < w_img - 1) & (v >= 0) & (v < h_img - 1)   # cells the camera can see

    @property
    def shape(self):
        return len(self.xs), len(self.ys)

    def ground_to_image(self, x, y):
        """Ground points (vehicle frame, z = 0) -> pixel coords (u, v) and a 'in front of camera' mask."""
        dx, dy, dz = np.asarray(x) - self.cam[0], np.asarray(y) - self.cam[1], -self.cam[2]
        zc = dx * self.fwd[0] + dz * self.fwd[2]
        yc = -(dx * self.up[0] + dz * self.up[2])
        xc = dy
        zs = np.maximum(zc, 1e-3)
        u = self.K[0, 0] * xc / zs + self.K[0, 2]
        v = self.K[1, 1] * yc / zs + self.K[1, 2]
        return u, v, zc > 0.5

    def warp(self, img, nearest=True):
        """Camera image (or class map) -> top-down view."""
        return cv2.remap(img, self.map_x, self.map_y,
                         cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def to_pixels(self, pts_xy):
        """Vehicle-frame points (N,2) -> bird's-eye image pixel coords (col, row) for drawing."""
        pts_xy = np.asarray(pts_xy, dtype=np.float64)
        col = (pts_xy[:, 1] - self.ys[0]) / self.res
        row = (self.xs[0] - pts_xy[:, 0]) / self.res
        return np.stack([col, row], 1)
