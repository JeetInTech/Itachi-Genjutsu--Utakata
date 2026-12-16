"""State machine and analytical 3D crow/feather swarm kinematics for shutter motion blur."""

from __future__ import annotations

import math
from enum import Enum, auto
import numpy as np


class EffectState(Enum):
    VISIBLE = auto()
    VANISHING = auto()
    INVISIBLE = auto()
    REAPPEARING = auto()


def _sample_mask_uvs(mask: np.ndarray | None, count: int, rng: np.random.Generator) -> np.ndarray:
    """Sample normalized (u, v) points weighted inside the person's segmentation mask."""
    if mask is not None and mask.size > 0:
        ys, xs = np.where(mask > 0.45)
        if len(xs) >= 24:
            idx = rng.integers(0, len(xs), size=count)
            h, w = mask.shape[:2]
            u = (xs[idx].astype(np.float32) + rng.uniform(-0.5, 0.5, count)) / max(w, 1)
            v = (ys[idx].astype(np.float32) + rng.uniform(-0.5, 0.5, count)) / max(h, 1)
            return np.stack([np.clip(u, 0.05, 0.95), np.clip(v, 0.05, 0.95)], axis=1).astype(np.float32)

    # Fallback torso/head ellipse near center-bottom
    angles = rng.uniform(0.0, 2.0 * math.pi, count)
    rad = np.sqrt(rng.uniform(0.0, 1.0, count))
    u = 0.5 + 0.19 * rad * np.cos(angles)
    v = 0.62 + 0.32 * rad * np.sin(angles)
    return np.stack([np.clip(u, 0.08, 0.92), np.clip(v, 0.12, 0.95)], axis=1).astype(np.float32)


def _uv_to_world(uv: np.ndarray, depth: np.ndarray, aspect: float, fov_y_deg: float = 52.0) -> np.ndarray:
    tan_half = math.tan(math.radians(fov_y_deg) * 0.5)
    x = (2.0 * uv[:, 0] - 1.0) * (-depth) * tan_half * aspect
    y = (1.0 - 2.0 * uv[:, 1]) * (-depth) * tan_half
    return np.stack([x, y, depth], axis=1).astype(np.float32)


class CrowSwarm:
    """Analytical kinematic swarm of 3D crows and tumbling feathers."""

    def __init__(self, aspect: float = 16.0 / 9.0, seed: int = 42) -> None:
        self.aspect = aspect
        self.rng = np.random.default_rng(seed)
        self.mode: str = "idle"  # "vanish" | "reappear" | "idle"
        self.elapsed: float = 0.0
        self.duration: float = 2.2

        # Crow arrays (N_crows)
        self.c_p0 = np.zeros((0, 3), dtype=np.float32)
        self.c_p1 = np.zeros((0, 3), dtype=np.float32)
        self.c_v0 = np.zeros((0, 3), dtype=np.float32)
        self.c_acc = np.zeros((0, 3), dtype=np.float32)
        self.c_delay = np.zeros((0,), dtype=np.float32)
        self.c_life = np.zeros((0,), dtype=np.float32)
        self.c_scale = np.zeros((0,), dtype=np.float32)
        self.c_flap_freq = np.zeros((0,), dtype=np.float32)
        self.c_flap_phase = np.zeros((0,), dtype=np.float32)
        self.c_roll_bias = np.zeros((0,), dtype=np.float32)
        self.c_swirl = np.zeros((0, 2), dtype=np.float32)  # (amp, freq)

        # Feather arrays (N_feathers)
        self.f_p0 = np.zeros((0, 3), dtype=np.float32)
        self.f_v0 = np.zeros((0, 3), dtype=np.float32)
        self.f_acc = np.zeros((0, 3), dtype=np.float32)
        self.f_delay = np.zeros((0,), dtype=np.float32)
        self.f_life = np.zeros((0,), dtype=np.float32)
        self.f_scale = np.zeros((0,), dtype=np.float32)
        self.f_rot0 = np.zeros((0, 3), dtype=np.float32)
        self.f_rot_vel = np.zeros((0, 3), dtype=np.float32)
        self.f_flutter = np.zeros((0, 2), dtype=np.float32)

    def trigger_vanish(self, mask: np.ndarray | None, num_crows: int = 96, num_feathers: int = 120) -> None:
        self.mode = "vanish"
        self.elapsed = 0.0
        self.duration = 2.25

        uv = _sample_mask_uvs(mask, num_crows, self.rng)
        z0 = self.rng.uniform(-2.65, -2.05, num_crows).astype(np.float32)
        self.c_p0 = _uv_to_world(uv, z0, self.aspect)
        self.c_p1 = self.c_p0.copy()

        # Radial outward burst from person centroid + strong forward rush toward camera
        center_xy = np.mean(self.c_p0[:, :2], axis=0)
        radial = self.c_p0[:, :2] - center_xy
        norm = np.linalg.norm(radial, axis=1, keepdims=True) + 1e-4
        dir_xy = radial / norm

        # Mix radial + random spread + slight upward lift
        spread_ang = np.arctan2(dir_xy[:, 1], dir_xy[:, 0]) + self.rng.normal(0.0, 0.55, num_crows)
        speed_xy = self.rng.uniform(1.6, 4.4, num_crows)
        vx = np.cos(spread_ang) * speed_xy
        vy = np.sin(spread_ang) * speed_xy + self.rng.uniform(0.35, 1.45, num_crows)

        # ~40% surge toward camera lens for dramatic foreground silhouettes
        forward_mask = self.rng.random(num_crows) < 0.42
        vz = np.where(
            forward_mask,
            self.rng.uniform(1.5, 3.2, num_crows),
            self.rng.uniform(-1.6, 0.6, num_crows),
        )
        self.c_v0 = np.stack([vx, vy, vz], axis=1).astype(np.float32)
        self.c_acc = np.stack(
            [
                self.rng.normal(0.0, 0.7, num_crows),
                self.rng.uniform(0.4, 1.5, num_crows),
                self.rng.normal(0.15, 0.4, num_crows),
            ],
            axis=1,
        ).astype(np.float32)

        self.c_delay = self.rng.uniform(0.03, 0.28, num_crows).astype(np.float32)
        self.c_life = self.rng.uniform(1.15, 1.95, num_crows).astype(np.float32)
        self.c_scale = self.rng.uniform(0.22, 0.44, num_crows).astype(np.float32)
        self.c_flap_freq = self.rng.uniform(6.0, 10.5, num_crows).astype(np.float32)
        self.c_flap_phase = self.rng.uniform(0.0, 2.0 * math.pi, num_crows).astype(np.float32)
        self.c_roll_bias = self.rng.uniform(-0.7, 0.7, num_crows).astype(np.float32)
        self.c_swirl = np.stack(
            [self.rng.uniform(0.08, 0.28, num_crows), self.rng.uniform(4.0, 8.0, num_crows)],
            axis=1,
        ).astype(np.float32)

        # Feathers burst + flutter lazily
        f_uv = _sample_mask_uvs(mask, num_feathers, self.rng)
        f_z0 = self.rng.uniform(-2.6, -1.7, num_feathers).astype(np.float32)
        self.f_p0 = _uv_to_world(f_uv, f_z0, self.aspect)
        f_ang = self.rng.uniform(0.0, 2.0 * math.pi, num_feathers)
        f_spd = self.rng.uniform(0.5, 2.9, num_feathers)
        self.f_v0 = np.stack(
            [
                np.cos(f_ang) * f_spd,
                np.sin(f_ang) * f_spd * 0.8 + self.rng.uniform(0.2, 1.2, num_feathers),
                self.rng.uniform(-0.4, 1.8, num_feathers),
            ],
            axis=1,
        ).astype(np.float32)
        self.f_acc = np.stack(
            [
                self.rng.normal(0.0, 0.4, num_feathers),
                self.rng.uniform(-1.3, -0.45, num_feathers),  # gravity drift
                self.rng.normal(0.0, 0.2, num_feathers),
            ],
            axis=1,
        ).astype(np.float32)
        self.f_delay = self.rng.uniform(0.04, 0.45, num_feathers).astype(np.float32)
        self.f_life = self.rng.uniform(1.3, 1.95, num_feathers).astype(np.float32)
        self.f_scale = self.rng.uniform(0.07, 0.17, num_feathers).astype(np.float32)
        self.f_rot0 = self.rng.uniform(0.0, 2.0 * math.pi, (num_feathers, 3)).astype(np.float32)
        self.f_rot_vel = self.rng.uniform(-9.0, 9.0, (num_feathers, 3)).astype(np.float32)
        self.f_flutter = np.stack(
            [self.rng.uniform(0.06, 0.22, num_feathers), self.rng.uniform(5.0, 11.0, num_feathers)],
            axis=1,
        ).astype(np.float32)

    def trigger_reappear(self, mask: np.ndarray | None, num_crows: int = 120, num_feathers: int = 105) -> None:
        self.mode = "reappear"
        self.elapsed = 0.0
        self.duration = 2.05

        uv_target = _sample_mask_uvs(mask, num_crows, self.rng)
        z_target = self.rng.uniform(-2.55, -2.05, num_crows).astype(np.float32)
        self.c_p1 = _uv_to_world(uv_target, z_target, self.aspect)

        # Spawn off-screen around perimeter + foreground
        edge_angles = self.rng.uniform(0.0, 2.0 * math.pi, num_crows)
        radius = self.rng.uniform(2.8, 4.6, num_crows)
        sx = np.cos(edge_angles) * radius * (self.aspect * 0.65)
        sy = np.sin(edge_angles) * radius + self.rng.uniform(-0.2, 0.8, num_crows)
        sz = self.rng.uniform(-2.9, -0.35, num_crows)
        self.c_p0 = np.stack([sx, sy, sz], axis=1).astype(np.float32)

        # Curved swirl velocity bias for Bezier/arc convergence
        self.c_v0 = np.stack(
            [
                self.rng.normal(0.0, 1.35, num_crows),
                self.rng.uniform(0.35, 1.7, num_crows),
                self.rng.normal(0.0, 0.55, num_crows),
            ],
            axis=1,
        ).astype(np.float32)
        # Store shoulder/lower-body straggler flag in acc[:, 0] for staggered sticking/melting
        lower_body = uv_target[:, 1] > 0.52
        self.c_acc = np.zeros_like(self.c_v0)
        self.c_acc[:, 0] = np.where(lower_body & (self.rng.random(num_crows) < 0.45), 1.0, 0.0)

        self.c_delay = self.rng.uniform(0.0, 0.24, num_crows).astype(np.float32)
        # Flight arrival time ~0.70..0.95s; total life includes sticking/clustering ~1.05..1.55s
        self.c_life = np.where(
            self.c_acc[:, 0] > 0.5,
            self.rng.uniform(1.25, 1.60, num_crows),
            self.rng.uniform(0.95, 1.25, num_crows),
        ).astype(np.float32)
        self.c_scale = self.rng.uniform(0.24, 0.44, num_crows).astype(np.float32)
        self.c_flap_freq = self.rng.uniform(6.5, 11.0, num_crows).astype(np.float32)
        self.c_flap_phase = self.rng.uniform(0.0, 2.0 * math.pi, num_crows).astype(np.float32)
        self.c_roll_bias = self.rng.uniform(-0.65, 0.65, num_crows).astype(np.float32)
        self.c_swirl = np.stack(
            [self.rng.uniform(0.10, 0.24, num_crows), self.rng.uniform(4.5, 8.0, num_crows)],
            axis=1,
        ).astype(np.float32)

        # Residual feathers swirling in and clinging briefly before drifting off
        f_uv = _sample_mask_uvs(mask, num_feathers, self.rng)
        f_z0 = self.rng.uniform(-2.5, -1.8, num_feathers).astype(np.float32)
        self.f_p0 = _uv_to_world(f_uv, f_z0, self.aspect)
        f_ang = self.rng.uniform(0.0, 2.0 * math.pi, num_feathers)
        f_spd = self.rng.uniform(0.5, 2.0, num_feathers)
        self.f_v0 = np.stack(
            [
                np.cos(f_ang) * f_spd,
                np.sin(f_ang) * f_spd * 0.65 + self.rng.uniform(0.0, 0.7, num_feathers),
                self.rng.uniform(-0.2, 1.2, num_feathers),
            ],
            axis=1,
        ).astype(np.float32)
        self.f_acc = np.stack(
            [
                self.rng.normal(0.0, 0.35, num_feathers),
                self.rng.uniform(-1.0, -0.35, num_feathers),
                self.rng.normal(0.0, 0.15, num_feathers),
            ],
            axis=1,
        ).astype(np.float32)
        self.f_delay = self.rng.uniform(0.55, 1.05, num_feathers).astype(np.float32)
        self.f_life = self.rng.uniform(0.75, 1.15, num_feathers).astype(np.float32)
        self.f_scale = self.rng.uniform(0.06, 0.15, num_feathers).astype(np.float32)
        self.f_rot0 = self.rng.uniform(0.0, 2.0 * math.pi, (num_feathers, 3)).astype(np.float32)
        self.f_rot_vel = self.rng.uniform(-8.0, 8.0, (num_feathers, 3)).astype(np.float32)
        self.f_flutter = np.stack(
            [self.rng.uniform(0.05, 0.18, num_feathers), self.rng.uniform(5.0, 10.0, num_feathers)],
            axis=1,
        ).astype(np.float32)

    def _eval_crows(self, t: float) -> np.ndarray:
        """Return instance buffer float32[K, 10]: (px, py, pz, scale, yaw, pitch, roll, flap, alpha, 0)."""
        if self.mode == "idle" or len(self.c_p0) == 0:
            return np.zeros((0, 10), dtype=np.float32)

        age = t - self.c_delay
        active = (age >= 0.0) & (age <= self.c_life)
        if not np.any(active):
            return np.zeros((0, 10), dtype=np.float32)

        a = age[active]
        u = np.clip(a / self.c_life[active], 0.0, 1.0)
        swirl_amp = self.c_swirl[active, 0]
        swirl_freq = self.c_swirl[active, 1]
        phase = self.c_flap_phase[active]

        if self.mode == "vanish":
            p0 = self.c_p0[active]
            v0 = self.c_v0[active]
            acc = self.c_acc[active]
            pos = p0 + v0 * a[:, None] + 0.5 * acc * (a[:, None] ** 2)
            vel = v0 + acc * a[:, None]
            # Aerodynamic wing-beat bob & lateral swirl
            pos[:, 0] += np.sin(a * swirl_freq + phase) * swirl_amp * u
            pos[:, 1] += np.cos(a * swirl_freq * 1.15 + phase) * swirl_amp * 0.7 * u
            alpha = np.clip(u / 0.08, 0.0, 1.0) * np.clip((1.0 - u) / 0.25, 0.0, 1.0)
            scale = self.c_scale[active] * (0.65 + 0.55 * np.clip(u / 0.18, 0.0, 1.0))
        else:
            # Quadratic Bezier convergence (u in [0, 0.70]) then stick/cluster tightly onto silhouette (u in [0.70, 1.0])
            p0 = self.c_p0[active]
            p1 = self.c_p1[active]
            ctrl = 0.5 * (p0 + p1) + self.c_v0[active] * 0.45
            flight_u = np.clip(u / 0.70, 0.0, 1.0)
            stick_u = np.clip((u - 0.70) / 0.30, 0.0, 1.0)
            s = flight_u * flight_u * (3.0 - 2.0 * flight_u)
            inv = 1.0 - s
            pos = (inv[:, None] ** 2) * p0 + (2.0 * inv[:, None] * s[:, None]) * ctrl + (s[:, None] ** 2) * p1
            vel = 2.0 * inv[:, None] * (ctrl - p0) + 2.0 * s[:, None] * (p1 - ctrl)
            # Tight flutter/huddle around p1 while sticking together into the body silhouette
            pos[:, 0] += np.sin(a * swirl_freq + phase) * swirl_amp * (inv + 0.25 * (1.0 - stick_u))
            pos[:, 1] += np.cos(a * swirl_freq + phase) * swirl_amp * 0.7 * (inv + 0.25 * (1.0 - stick_u))
            # Keep nose pointed roughly toward silhouette center during settle
            vel = np.where((flight_u >= 0.98)[:, None], (p1 - ctrl) * 0.35 + np.array([[0.0, 0.05, 0.15]], dtype=np.float32), vel)
            alpha = np.clip(u / 0.10, 0.0, 1.0) * (1.0 - np.clip((u - 0.80) / 0.20, 0.0, 1.0) ** 1.6)
            scale = self.c_scale[active] * (1.12 - 0.15 * s - 0.58 * stick_u)

        # Clip crows that fly behind camera near plane
        in_front = pos[:, 2] < -0.28
        if not np.any(in_front):
            return np.zeros((0, 10), dtype=np.float32)

        pos = pos[in_front]
        vel = vel[in_front]
        a = a[in_front]
        alpha = alpha[in_front]
        scale = scale[in_front]
        freq = self.c_flap_freq[active][in_front]
        ph = phase[in_front]
        roll_bias = self.c_roll_bias[active][in_front]

        # Orient +Z along flight velocity vector
        yaw = np.arctan2(vel[:, 0], vel[:, 2])
        horiz = np.hypot(vel[:, 0], vel[:, 2]) + 1e-4
        pitch = -np.arctan2(vel[:, 1], horiz)
        roll = roll_bias + 0.45 * np.sin(a * 4.5 + ph)
        flap = a * (2.0 * math.pi * freq) + ph

        out = np.zeros((len(pos), 10), dtype=np.float32)
        out[:, 0:3] = pos
        out[:, 3] = scale
        out[:, 4] = yaw
        out[:, 5] = pitch
        out[:, 6] = roll
        out[:, 7] = flap
        out[:, 8] = alpha
        return out

    def _eval_feathers(self, t: float) -> np.ndarray:
        """Return feather instance buffer float32[K, 10]: (px, py, pz, scale, yaw, pitch, roll, 0, alpha, 1)."""
        if self.mode == "idle" or len(self.f_p0) == 0:
            return np.zeros((0, 10), dtype=np.float32)

        age = t - self.f_delay
        active = (age >= 0.0) & (age <= self.f_life)
        if not np.any(active):
            return np.zeros((0, 10), dtype=np.float32)

        a = age[active]
        u = np.clip(a / self.f_life[active], 0.0, 1.0)
        pos = self.f_p0[active] + self.f_v0[active] * a[:, None] + 0.5 * self.f_acc[active] * (a[:, None] ** 2)
        fl_amp = self.f_flutter[active, 0]
        fl_freq = self.f_flutter[active, 1]
        rot = self.f_rot0[active] + self.f_rot_vel[active] * a[:, None]
        pos[:, 0] += np.sin(a * fl_freq + rot[:, 0]) * fl_amp
        pos[:, 1] += np.cos(a * fl_freq * 0.8 + rot[:, 1]) * fl_amp * 0.5

        in_front = pos[:, 2] < -0.28
        if not np.any(in_front):
            return np.zeros((0, 10), dtype=np.float32)

        pos = pos[in_front]
        rot = rot[in_front]
        u = u[in_front]
        alpha = np.clip(u / 0.1, 0.0, 1.0) * np.clip((1.0 - u) / 0.3, 0.0, 1.0) * 0.92
        scale = self.f_scale[active][in_front]

        out = np.zeros((len(pos), 10), dtype=np.float32)
        out[:, 0:3] = pos
        out[:, 3] = scale
        out[:, 4:7] = rot
        out[:, 7] = 0.0
        out[:, 8] = alpha
        out[:, 9] = 1.0
        return out

    def sample_at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (crow_instances, feather_instances) at continuous time t."""
        return self._eval_crows(t), self._eval_feathers(t)
