"""Snow-covered road effect, applied to a camera image using CARLA's semantic tags.

No falling snow or fog: only the ground (road, lane markings, sidewalks, terrain) gets covered.
The original pixel brightness is kept as shading, so shadows and road texture stay anchored to the
world while the car drives (no "snow pattern stuck to the screen").

    snow = SnowRenderer()                      # create once
    snowy = snow.apply(bgr, tags, level=0.8)   # level: 0 = clear ... 1 = heavy (markings invisible)

This file does not import carla, so the training code can use it on any machine.
"""
import cv2
import numpy as np

# CARLA 0.9.15 semantic tag ids (same values as carla.CityObjectLabel)
DEFAULT_TAGS = dict(road=1, roadline=24, sidewalk=2, terrain=10, ground=25)

PRESETS = {"clear": 0.0, "light": 0.35, "medium": 0.65, "heavy": 1.0}

SNOW_BGR = np.array([246, 240, 233], dtype=np.float32)      # slightly blue-white
BANK_BGR = np.array([252, 249, 245], dtype=np.float32)      # brighter, for sidewalks / snowbanks


class SnowRenderer:
    def __init__(self, tags=None, seed=0):
        t = dict(DEFAULT_TAGS, **(tags or {}))
        self.road_tags = np.array([t["road"], t["roadline"]], dtype=np.uint8)
        self.bank_tags = np.array([t["sidewalk"], t["terrain"], t["ground"]], dtype=np.uint8)
        self.roadline_tag = t["roadline"]
        self.rng = np.random.default_rng(seed)
        self._noise_cache = {}

    # ------------------------------------------------------------ helpers
    def _patch_noise(self, h, w):
        """Smooth 0..1 noise used for patchy coverage at light / medium snow (cached per size)."""
        if (h, w) not in self._noise_cache:
            coarse = cv2.resize(self.rng.random((h // 40 + 2, w // 40 + 2)).astype(np.float32),
                                (w, h), interpolation=cv2.INTER_CUBIC)
            mid = cv2.resize(self.rng.random((h // 12 + 2, w // 12 + 2)).astype(np.float32),
                             (w, h), interpolation=cv2.INTER_CUBIC)
            n = 0.65 * coarse + 0.35 * mid
            n = (n - n.min()) / (n.max() - n.min() + 1e-6)
            self._noise_cache[(h, w)] = n
        return self._noise_cache[(h, w)]

    @staticmethod
    def _coverage(noise, level, strength=1.0):
        """Per-pixel snow coverage 0..1. Patchy at low levels, complete at level 1."""
        cov = level * 1.25 * strength + (noise - 0.5) * 0.9 * (1.0 - level)
        cov = np.clip(cov, 0.0, 1.0) * min(1.0, level * 5.0)
        return cov

    def _grain(self, h, w):
        """Fine grain, cut from a larger cached noise field at a random offset (cheap per frame)."""
        key = ("grain", h, w)
        if key not in self._noise_cache:
            self._noise_cache[key] = self.rng.normal(0.0, 3.5, size=(h + 64, w + 64)).astype(np.float32)
        big = self._noise_cache[key]
        y, x = self.rng.integers(0, 64, size=2)
        return big[y:y + h, x:x + w]

    @staticmethod
    def _median(values, default):
        """Fast approximate median (subsampled)."""
        return float(np.median(values[::7])) if values.size else default

    # ------------------------------------------------------------ main
    def apply(self, bgr, tags, level, grain=True):
        """Return a copy of `bgr` (HxWx3 uint8) with the ground covered by snow at `level` (0..1)."""
        level = float(np.clip(level, 0.0, 1.0))
        if level <= 0.0:
            return bgr.copy()
        h, w = tags.shape

        road = np.isin(tags, self.road_tags)           # asphalt + lane markings
        line = tags == self.roadline_tag
        bank = np.isin(tags, self.bank_tags)           # sidewalks, terrain, ground
        ground = road | bank

        # Brightness used for shading. Lane-marking pixels take the asphalt brightness, otherwise
        # bright paint would still shine through the snow.
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        lum = gray.copy()
        asphalt = road & ~line
        ref_road = self._median(lum[asphalt], 0.3)
        ref_bank = self._median(lum[bank], 0.5)
        lum[line] = ref_road
        lum = cv2.blur(lum, (5, 5))

        # Per-pixel snow coverage (alpha) for the whole frame.
        noise = self._patch_noise(h, w)
        cov_road = self._coverage(noise, level)
        alpha = np.where(line, np.clip(cov_road * 1.3, 0.0, 1.0), cov_road)   # markings vanish a bit faster
        alpha = np.where(road, alpha, 0.0)
        alpha = np.where(bank, self._coverage(noise, level, strength=1.4), alpha)  # snowbanks cover first
        alpha = alpha.astype(np.float32)

        # Snow colour with the original shading (shadows, texture), relative to each region's median.
        shade = np.where(road,
                         np.clip(0.93 + 1.2 * (lum - ref_road), 0.50, 1.04),
                         np.clip(0.98 + 1.0 * (lum - ref_bank), 0.55, 1.06)).astype(np.float32)
        g = self._grain(h, w) if grain else 0.0

        # Winter colour grade on everything that is not ground: slightly cooler, less saturated.
        k = np.where(ground, 0.0, 0.25 * level).astype(np.float32)
        gray255 = gray * 255.0

        # Blend one colour channel at a time: 2-D arrays are much faster than (H, W, 1) broadcasting.
        planes = []
        for c, (snow_c, bank_c, tint) in enumerate(zip(SNOW_BGR, BANK_BGR, (1.06, 1.0, 0.95))):
            src = bgr[:, :, c].astype(np.float32)
            snow = np.where(road, snow_c, bank_c).astype(np.float32) * shade + g
            o = src + alpha * (snow - src)
            o += k * (gray255 * tint - o)
            planes.append(np.clip(o, 0, 255).astype(np.uint8))
        return cv2.merge(planes)
