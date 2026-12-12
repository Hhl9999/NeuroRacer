"""game.py — Headless 2D self-driving racing car simulation + raycast sensors.

Provides the exact interface expected by Evolution (reset, observe, step,
fitness, progress, lap_time_sec) and stores live ray endpoints for visual
rendering of the AI's vision rays.
"""

from __future__ import annotations

import math

import numpy as np

from .core import RAY_ANGLES_DEG
from .track import Track

FPS = 60
CAR_RADIUS = 7.0
MAX_RAY_DIST = 220.0
MAX_SPEED = 5.4
ACCEL = 0.17
BRAKE_DECEL = 0.28
DRAG = 0.985
BASE_TURN = 0.068
MAX_FRAMES = 2200
IDLE_LIMIT = 155

RAY_ANGLES_RAD: tuple[float, ...] = tuple(math.radians(a) for a in RAY_ANGLES_DEG)


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % math.tau - math.pi


class RacerGame:
    """Single car racing instance on a shared Track."""

    def __init__(self, track: Track, target_laps: int = 1) -> None:
        self.track = track
        self.target_laps = max(1, int(target_laps))
        self.total_cp_target = self.track.num_cp * self.target_laps
        self.x: float = 0.0
        self.y: float = 0.0
        self.angle: float = 0.0
        self.speed: float = 0.0
        self.ang_vel: float = 0.0

        self.alive: bool = True
        self.won: bool = False
        self.frame: int = 0
        self.finish_frame: int = 0
        self.idle_frames: int = 0

        self.cp_idx: int = 0
        self.cp_frac: float = 0.0
        self.best_progress: float = 0.0
        self.lat_offset: float = 0.0
        self.heading_sin: float = 0.0
        self.speed_sum: float = 0.0

        # Cached raycast hits for UI rendering: list of (norm_dist, hit_x, hit_y)
        self.rays: list[tuple[float, float, float]] = [
            (1.0, 0.0, 0.0) for _ in RAY_ANGLES_RAD
        ]
        self.trail: list[tuple[float, float]] = []
        self.reset()

    def reset(self) -> None:
        self.x = self.track.start_x
        self.y = self.track.start_y
        self.angle = self.track.start_angle
        self.speed = 0.6
        self.ang_vel = 0.0

        self.alive = True
        self.won = False
        self.frame = 0
        self.finish_frame = 0
        self.idle_frames = 0

        self.cp_idx = 0
        self.cp_frac = 0.0
        self.best_progress = 0.0
        self.lat_offset = 0.0
        self.heading_sin = 0.0
        self.speed_sum = 0.0
        self.trail = [(self.x, self.y)]
        self._update_sensors()

    def _update_sensors(self) -> None:
        track = self.track
        x, y, angle = self.x, self.y, self.angle
        rays = self.rays
        for i, rel in enumerate(RAY_ANGLES_RAD):
            a = angle + rel
            dist, hx, hy = track.cast_ray(x, y, math.cos(a), math.sin(a), MAX_RAY_DIST)
            rays[i] = (dist / MAX_RAY_DIST, hx, hy)

        _, lat = track.project_segment(self.cp_idx, x, y)
        self.lat_offset = max(-1.0, min(1.0, lat / track.half_width))
        seg_angle = float(track.seg_angle[self.cp_idx % track.num_cp])
        self.heading_sin = math.sin(_wrap_angle(angle - seg_angle))

    def observe(self, out: np.ndarray) -> None:
        """Write 11 normalized sensor inputs into `out`."""
        for i in range(7):
            out[i] = self.rays[i][0]
        out[7] = self.speed / MAX_SPEED
        out[8] = self.ang_vel / BASE_TURN
        out[9] = self.lat_offset
        out[10] = self.heading_sin

    def step(self, left: bool, right: bool, gas: bool, brake: bool) -> None:
        if not self.alive or self.won:
            return

        self.frame += 1

        # Longitudinal dynamics
        if gas:
            self.speed += ACCEL
        if brake:
            self.speed -= BRAKE_DECEL
        self.speed *= DRAG
        if self.speed > MAX_SPEED:
            self.speed = MAX_SPEED
        elif self.speed < 0.0:
            self.speed = 0.0

        # Lateral steering dynamics (braking improves cornering tightness)
        steer = (1.0 if right else 0.0) - (1.0 if left else 0.0)
        if steer != 0.0 and self.speed > 0.08:
            speed_ratio = self.speed / MAX_SPEED
            turn_scale = min(1.0, self.speed / 1.4) * (1.12 - 0.24 * speed_ratio)
            self.ang_vel = steer * BASE_TURN * turn_scale
            self.angle = _wrap_angle(self.angle + self.ang_vel)
            # Subtle tire scrub when cornering at high speed
            self.speed *= 0.994
        else:
            self.ang_vel *= 0.6

        # Integrate position
        self.x += math.cos(self.angle) * self.speed
        self.y += math.sin(self.angle) * self.speed
        self.speed_sum += self.speed

        if self.frame % 3 == 0:
            self.trail.append((self.x, self.y))
            if len(self.trail) > 90:
                self.trail.pop(0)

        # Wall collision check (O(1) SDF lookup)
        if self.track.wall_distance(self.x, self.y) <= CAR_RADIUS:
            self.alive = False
            self._update_sensors()
            return

        # Advance sequential checkpoints along the circuit
        self._update_progress()

        # Check lap(s) completion
        if self.cp_idx >= self.total_cp_target:
            self.won = True
            self.finish_frame = self.frame
            self.best_progress = 1.0
            self._update_sensors()
            return

        # Timeout or stalled car check
        if self.idle_frames > IDLE_LIMIT or self.frame >= MAX_FRAMES:
            self.alive = False

        self._update_sensors()

    def _update_progress(self) -> None:
        track = self.track
        # Advance through up to 4 forward checkpoints per frame (guarded by lateral corridor)
        for _ in range(4):
            along, lat = track.project_segment(self.cp_idx, self.x, self.y)
            if abs(lat) > track.half_width * 1.55:
                break
            if along >= 1.0:
                self.cp_idx += 1
                if self.cp_idx >= self.total_cp_target:
                    self.cp_frac = 0.0
                    break
            else:
                self.cp_frac = max(0.0, min(1.0, along))
                break

        prog = min(1.0, (self.cp_idx + self.cp_frac) / self.total_cp_target)
        if prog > self.best_progress + 0.0008:
            self.best_progress = prog
            self.idle_frames = 0
        else:
            self.idle_frames += 1

    def avg_speed(self) -> float:
        return self.speed_sum / max(1, self.frame)

    def progress(self) -> float:
        return self.best_progress

    def lap_time_sec(self) -> float | None:
        if not self.won:
            return None
        return self.finish_frame / FPS

    def fitness(self) -> float:
        avg_speed = self.speed_sum / max(1, self.frame)
        base = self.best_progress * 1000.0
        speed_bonus = avg_speed * 18.0 * min(1.0, self.best_progress * 2.5)
        win_bonus = (
            900.0 + max(0.0, (MAX_FRAMES - self.finish_frame) * 1.2)
            if self.won
            else 0.0
        )
        return base + speed_bonus + win_bonus
