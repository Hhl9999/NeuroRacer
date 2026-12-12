"""track.py — Challenging closed-circuit race tracks with SDF wall + obstacle raycasting.

Each track is built from control points via closed Catmull-Rom splines,
resampled to uniform arc-length checkpoints, and baked into a 2D Signed
Distance Field (SDF) that includes BOTH track boundaries AND on-track
chicane barriers/obstacles so collisions are O(1) and all 7 laser rays
detect walls and obstacles seamlessly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .core import RNG

WORLD_W = 840
WORLD_H = 600
SDF_SCALE = 2  # 2px per grid cell -> 420x300 SDF grid


def _catmull_rom_closed(ctrl: np.ndarray, samples_per_seg: int = 24) -> np.ndarray:
    """Evaluate a closed Catmull-Rom spline through control points."""
    n = len(ctrl)
    pts = []
    for i in range(n):
        p0 = ctrl[(i - 1) % n]
        p1 = ctrl[i]
        p2 = ctrl[(i + 1) % n]
        p3 = ctrl[(i + 2) % n]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            pos = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            pts.append(pos)
    return np.asarray(pts, dtype=np.float32)


def _resample_closed(pts: np.ndarray, num_points: int) -> np.ndarray:
    """Resample a closed polyline into `num_points` evenly spaced points."""
    closed = np.vstack([pts, pts[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    targets = np.linspace(0.0, total, num_points, endpoint=False)
    xs = np.interp(targets, cum, closed[:, 0])
    ys = np.interp(targets, cum, closed[:, 1])
    return np.stack([xs, ys], axis=1).astype(np.float32)


def _build_sdf(
    centerline: np.ndarray,
    half_width: float,
    obstacles: list[tuple[float, float, float]],
) -> np.ndarray:
    """Compute signed distance to track walls & obstacles (positive inside drivable road)."""
    gw = WORLD_W // SDF_SCALE
    gh = WORLD_H // SDF_SCALE
    gx = (np.arange(gw, dtype=np.float32) + 0.5) * SDF_SCALE
    gy = (np.arange(gh, dtype=np.float32) + 0.5) * SDF_SCALE
    grid_x, grid_y = np.meshgrid(gx, gy)  # shape (gh, gw)

    a = centerline
    b = np.roll(centerline, -1, axis=0)
    ab = b - a
    ab_len2 = np.maximum(np.sum(ab * ab, axis=1), 1e-6)

    min_d2 = np.full((gh, gw), 1e12, dtype=np.float32)
    batch = 32
    n = len(a)
    for start in range(0, n, batch):
        end = min(n, start + batch)
        ax = a[start:end, 0][:, None, None]
        ay = a[start:end, 1][:, None, None]
        abx = ab[start:end, 0][:, None, None]
        aby = ab[start:end, 1][:, None, None]
        l2 = ab_len2[start:end][:, None, None]

        apx = grid_x[None, :, :] - ax
        apy = grid_y[None, :, :] - ay
        t = np.clip((apx * abx + apy * aby) / l2, 0.0, 1.0)
        cx = ax + t * abx
        cy = ay + t * aby
        d2 = (grid_x[None, :, :] - cx) ** 2 + (grid_y[None, :, :] - cy) ** 2
        batch_min = np.min(d2, axis=0)
        np.minimum(min_d2, batch_min, out=min_d2)

    sdf = (half_width - np.sqrt(min_d2)).astype(np.float32)

    # Bake circular chicane barriers/obstacles directly into the SDF
    for ox, oy, orad in obstacles:
        obs_d = np.hypot(grid_x - ox, grid_y - oy).astype(np.float32) - float(orad)
        np.minimum(sdf, obs_d, out=sdf)

    return sdf


@dataclass
class TrackTheme:
    name: str
    bg: tuple[int, int, int]
    grass_accent: tuple[int, int, int]
    asphalt: tuple[int, int, int]
    asphalt_edge: tuple[int, int, int]
    kerb_a: tuple[int, int, int]
    kerb_b: tuple[int, int, int]


THEMES: tuple[TrackTheme, ...] = (
    TrackTheme(
        name="Club Chicane",
        bg=(17, 25, 22),
        grass_accent=(22, 34, 28),
        asphalt=(40, 44, 54),
        asphalt_edge=(58, 66, 82),
        kerb_a=(220, 62, 62),
        kerb_b=(236, 240, 244),
    ),
    TrackTheme(
        name="Alpine Switchbacks",
        bg=(28, 22, 19),
        grass_accent=(38, 29, 24),
        asphalt=(43, 45, 53),
        asphalt_edge=(66, 70, 82),
        kerb_a=(235, 134, 42),
        kerb_b=(240, 236, 224),
    ),
    TrackTheme(
        name="Monaco Gauntlet",
        bg=(16, 20, 30),
        grass_accent=(22, 28, 42),
        asphalt=(37, 41, 52),
        asphalt_edge=(62, 72, 92),
        kerb_a=(56, 189, 248),
        kerb_b=(235, 242, 252),
    ),
    TrackTheme(
        name="Hard Procedural",
        bg=(20, 24, 28),
        grass_accent=(28, 34, 40),
        asphalt=(42, 46, 56),
        asphalt_edge=(64, 72, 88),
        kerb_a=(168, 85, 247),
        kerb_b=(236, 240, 248),
    ),
)


class Track:
    """Closed race circuit with precomputed geometry, checkpoints, obstacles, and SDF."""

    def __init__(
        self,
        name: str,
        control_points: list[tuple[float, float]],
        half_width: float,
        theme: TrackTheme,
        *,
        difficulty: str = "Medium",
        obstacle_specs: list[tuple[float, float, float]] | None = None,
        num_checkpoints: int = 180,
    ) -> None:
        """Build track.

        obstacle_specs: list of (progress_frac in (0, 1), lateral_frac in [-1, 1], radius_px)
        """
        self.name = name
        self.difficulty = difficulty
        self.half_width = float(half_width)
        self.theme = theme

        ctrl = np.asarray(control_points, dtype=np.float32)
        dense = _catmull_rom_closed(ctrl, samples_per_seg=24)
        self.center = _resample_closed(dense, num_checkpoints)
        self.num_cp = len(self.center)

        nxt = np.roll(self.center, -1, axis=0)
        seg = nxt - self.center
        self.seg_len = np.hypot(seg[:, 0], seg[:, 1]).astype(np.float32)
        self.tangent = (seg / np.maximum(self.seg_len[:, None], 1e-6)).astype(np.float32)
        self.normal = np.stack([-self.tangent[:, 1], self.tangent[:, 0]], axis=1).astype(
            np.float32
        )
        self.seg_angle = np.arctan2(self.tangent[:, 1], self.tangent[:, 0]).astype(
            np.float32
        )

        self.left_wall = self.center - self.normal * self.half_width
        self.right_wall = self.center + self.normal * self.half_width

        # Resolve obstacle specs into world (x, y, radius) positions
        self.obstacles: list[tuple[float, float, float]] = []
        for prog_frac, lat_frac, radius in obstacle_specs or []:
            idx = int(prog_frac * self.num_cp) % self.num_cp
            cx = float(self.center[idx, 0] + self.normal[idx, 0] * (lat_frac * self.half_width))
            cy = float(self.center[idx, 1] + self.normal[idx, 1] * (lat_frac * self.half_width))
            self.obstacles.append((cx, cy, float(radius)))

        self.start_x = float(self.center[0, 0])
        self.start_y = float(self.center[0, 1])
        self.start_angle = float(self.seg_angle[0])

        self.sdf = _build_sdf(self.center, self.half_width, self.obstacles)
        self.sdf_h, self.sdf_w = self.sdf.shape
        self.total_length = float(np.sum(self.seg_len))

    def wall_distance(self, x: float, y: float) -> float:
        """Signed distance to nearest wall or obstacle (>0 inside clear road)."""
        gx = int(x * (1.0 / SDF_SCALE))
        gy = int(y * (1.0 / SDF_SCALE))
        if gx < 0 or gx >= self.sdf_w or gy < 0 or gy >= self.sdf_h:
            return -10.0
        return float(self.sdf[gy, gx])

    def cast_ray(
        self, x: float, y: float, dx: float, dy: float, max_dist: float = 220.0
    ) -> tuple[float, float, float]:
        """Sphere-trace a ray against the combined wall+obstacle SDF."""
        sdf = self.sdf
        sdf_w = self.sdf_w
        sdf_h = self.sdf_h
        inv_s = 1.0 / SDF_SCALE

        t = 0.0
        for _ in range(30):
            rx = x + dx * t
            ry = y + dy * t
            gx = int(rx * inv_s)
            gy = int(ry * inv_s)
            if gx < 0 or gx >= sdf_w or gy < 0 or gy >= sdf_h:
                return t, rx, ry
            d = float(sdf[gy, gx])
            if d <= 1.0:
                return t, rx, ry
            step = d * 0.9 if d > 2.5 else 2.0
            t += step
            if t >= max_dist:
                return max_dist, x + dx * max_dist, y + dy * max_dist
        return max_dist, x + dx * max_dist, y + dy * max_dist

    def project_segment(self, cp_idx: int, x: float, y: float) -> tuple[float, float]:
        """Return (t_along_segment, signed_lateral_offset) for checkpoint segment `cp_idx`."""
        idx = cp_idx % self.num_cp
        px = x - float(self.center[idx, 0])
        py = y - float(self.center[idx, 1])
        tx = float(self.tangent[idx, 0])
        ty = float(self.tangent[idx, 1])
        nx = float(self.normal[idx, 0])
        ny = float(self.normal[idx, 1])
        along = (px * tx + py * ty) / max(float(self.seg_len[idx]), 1e-6)
        lat = px * nx + py * ny
        return along, lat


def _make_hard_procedural(seed: int) -> tuple[list[tuple[float, float]], list[tuple[float, float, float]]]:
    """Generate a challenging multi-bend procedural circuit with staggered obstacles."""
    rng = RNG(seed * 7919 + 4211)
    n_ctrl = 16
    a2 = (rng.next() - 0.5) * 0.42
    p2 = rng.next() * math.tau
    a3 = (rng.next() - 0.5) * 0.34
    p3 = rng.next() * math.tau
    a4 = (rng.next() - 0.5) * 0.24
    p4 = rng.next() * math.tau
    a5 = (rng.next() - 0.5) * 0.16
    p5 = rng.next() * math.tau

    cx, cy = WORLD_W * 0.5, WORLD_H * 0.5
    rx_base, ry_base = 315.0, 210.0
    pts: list[tuple[float, float]] = []
    for i in range(n_ctrl):
        theta = (i / n_ctrl) * math.tau
        scale = (
            1.0
            + a2 * math.cos(2 * theta + p2)
            + a3 * math.cos(3 * theta + p3)
            + a4 * math.cos(4 * theta + p4)
            + a5 * math.cos(5 * theta + p5)
        )
        scale = max(0.50, min(1.16, scale))
        x = max(72.0, min(WORLD_W - 72.0, cx + math.cos(theta) * rx_base * scale))
        y = max(72.0, min(WORLD_H - 72.0, cy + math.sin(theta) * ry_base * scale))
        pts.append((x, y))

    # Place 5 staggered chicane barriers around the circuit (skip start zone)
    obs: list[tuple[float, float, float]] = []
    for k in range(5):
        prog = 0.14 + k * 0.175 + (rng.next() - 0.5) * 0.04
        side = 0.44 if (k % 2 == 0) else -0.44
        obs.append((prog, side, 7.5))
    return pts, obs


def build_track(track_id: int, seed: int = 1) -> Track:
    """Create one of the 4 challenging tracks (0..3)."""
    tid = track_id % 4
    if tid == 0:
        # Track 1: Medium-Hard Club Chicane (narrower + S-bend + 2 road barriers)
        ctrl = [
            (185, 110),
            (435, 95),
            (690, 120),
            (748, 235),
            (645, 315),
            (515, 290),
            (455, 375),
            (595, 455),
            (510, 520),
            (270, 505),
            (120, 445),
            (110, 285),
        ]
        obs = [
            (0.14, 0.42, 8.5),   # Right-side barrier on opening straight
            (0.76, -0.42, 8.5),  # Left-side barrier on back straight
        ]
        return Track(
            "Track 1: Club Chicane",
            ctrl,
            half_width=35.0,
            theme=THEMES[0],
            difficulty="Medium",
            obstacle_specs=obs,
        )

    if tid == 1:
        # Track 2: Hard Alpine Switchbacks (narrow 29px + back-to-back hairpins + 4 barriers)
        ctrl = [
            (155, 100),
            (425, 86),
            (705, 108),
            (752, 215),
            (605, 255),
            (485, 210),
            (375, 275),
            (495, 345),
            (708, 375),
            (705, 502),
            (465, 522),
            (315, 452),
            (170, 510),
            (92, 405),
            (168, 292),
            (98, 192),
        ]
        obs = [
            (0.10, 0.44, 7.5),
            (0.37, -0.42, 7.5),
            (0.62, 0.44, 7.5),
            (0.84, -0.42, 7.5),
        ]
        return Track(
            "Track 2: Alpine Switchbacks",
            ctrl,
            half_width=29.0,
            theme=THEMES[1],
            difficulty="Hard",
            obstacle_specs=obs,
        )

    if tid == 2:
        # Track 3: Extreme Monaco Gauntlet (tight 25px street walls + rapid chicanes + 6 barriers)
        ctrl = [
            (140, 96),
            (355, 86),
            (535, 138),
            (710, 102),
            (758, 200),
            (640, 248),
            (520, 218),
            (425, 282),
            (565, 340),
            (735, 362),
            (736, 488),
            (575, 524),
            (435, 446),
            (305, 520),
            (140, 504),
            (88, 392),
            (188, 328),
            (96, 246),
            (152, 165),
        ]
        obs = [
            (0.08, 0.45, 6.5),
            (0.24, -0.45, 6.5),
            (0.41, 0.45, 6.5),
            (0.56, -0.45, 6.5),
            (0.73, 0.45, 6.5),
            (0.89, -0.45, 6.5),
        ]
        return Track(
            "Track 3: Monaco Gauntlet",
            ctrl,
            half_width=25.0,
            theme=THEMES[2],
            difficulty="Extreme",
            obstacle_specs=obs,
            num_checkpoints=200,
        )

    # Track 4: Hard Procedural Circuit (narrow 28px + 5 seeded barriers)
    ctrl, obs = _make_hard_procedural(seed)
    return Track(
        f"Track 4: Hard Procedural #{seed}",
        ctrl,
        half_width=28.0,
        theme=THEMES[3],
        difficulty="Hard",
        obstacle_specs=obs,
    )
