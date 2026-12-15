"""Procedural 3D articulated crow mesh and 3D feather mesh for OpenGL instanced rendering."""

from __future__ import annotations

import math
import numpy as np


def _add_tri(verts: list[list[float]], a: tuple[float, ...], b: tuple[float, ...], c: tuple[float, ...]) -> None:
    verts.append(list(a))
    verts.append(list(b))
    verts.append(list(c))


def _add_quad(
    verts: list[list[float]],
    a: tuple[float, ...],
    b: tuple[float, ...],
    c: tuple[float, ...],
    d: tuple[float, ...],
) -> None:
    _add_tri(verts, a, b, c)
    _add_tri(verts, a, c, d)


def build_crow_mesh() -> np.ndarray:
    """
    Build a 3D articulated crow silhouette mesh.

    Vertex layout: (px, py, pz, wing_side, wing_flex) -> float32[N, 5]
      - +z is forward (beak), -z is backward (tail), +x is right wing, +y is up.
      - wing_side in [-1, 1]: 0 for body/head/tail, +/-span for wings.
      - wing_flex in [0, 1]: trailing-edge / tip flexibility factor.
    """
    verts: list[list[float]] = []

    # 1. Fuselage / torso profile along z (symmetric in x, slight dorsal thickness in y)
    torso_rings = [
        # (z, half_width, y_top, y_bot)
        (0.56, 0.004, 0.015, 0.005),   # sharp beak tip
        (0.42, 0.032, 0.050, -0.010),  # beak base / brow
        (0.32, 0.062, 0.082, -0.032),  # head crown
        (0.22, 0.068, 0.068, -0.048),  # neck
        (0.10, 0.112, 0.072, -0.070),  # chest / shoulders
        (-0.08, 0.098, 0.056, -0.058), # mid torso
        (-0.26, 0.052, 0.028, -0.024), # tail base
    ]

    for i in range(len(torso_rings) - 1):
        z0, w0, yt0, yb0 = torso_rings[i]
        z1, w1, yt1, yb1 = torso_rings[i + 1]
        # Top, bottom, and side facets for 3D depth from every camera angle
        tl0, tr0 = (-w0, yt0 * 0.5, z0, 0.0, 0.0), (w0, yt0 * 0.5, z0, 0.0, 0.0)
        tl1, tr1 = (-w1, yt1 * 0.5, z1, 0.0, 0.0), (w1, yt1 * 0.5, z1, 0.0, 0.0)
        top0, top1 = (0.0, yt0, z0, 0.0, 0.0), (0.0, yt1, z1, 0.0, 0.0)
        bot0, bot1 = (0.0, yb0, z0, 0.0, 0.0), (0.0, yb1, z1, 0.0, 0.0)

        _add_quad(verts, tl0, top0, top1, tl1)
        _add_quad(verts, top0, tr0, tr1, top1)
        _add_quad(verts, tr0, bot0, bot1, tr1)
        _add_quad(verts, bot0, tl0, tl1, bot1)

    # 2. Fanned tail (5 splayed crow tail feathers)
    num_tail = 5
    tail_root_z = -0.24
    tail_len = 0.44
    for i in range(num_tail):
        frac = (i / (num_tail - 1)) - 0.5  # -0.5 to +0.5
        ang = frac * 0.62
        ang_l = ang - 0.085
        ang_r = ang + 0.085
        r0 = 0.045
        r1 = tail_len * (1.0 - 0.14 * abs(frac))
        p0_l = (math.sin(ang_l) * r0, 0.006, tail_root_z - math.cos(ang_l) * 0.02, 0.0, 0.2)
        p0_r = (math.sin(ang_r) * r0, 0.006, tail_root_z - math.cos(ang_r) * 0.02, 0.0, 0.2)
        p1_l = (math.sin(ang_l) * r1, -0.012, tail_root_z - math.cos(ang_l) * r1, 0.0, 0.35)
        p1_r = (math.sin(ang_r) * r1, -0.012, tail_root_z - math.cos(ang_r) * r1, 0.0, 0.35)
        _add_quad(verts, p0_l, p0_r, p1_r, p1_l)

    # 3. Articulated swept wings (left = -1, right = +1)
    # Control stations along half-wingspan: (span_x, z_lead, z_trail, thickness)
    wing_stations = [
        (0.08, 0.15, -0.14, 0.022),
        (0.28, 0.20, -0.18, 0.018),
        (0.52, 0.24, -0.21, 0.014),  # wrist / alula bend
        (0.76, 0.18, -0.23, 0.010),
        (0.98, 0.07, -0.24, 0.007),
    ]

    for side in (-1.0, 1.0):
        for i in range(len(wing_stations) - 1):
            x0, zl0, zt0, th0 = wing_stations[i]
            x1, zl1, zt1, th1 = wing_stations[i + 1]
            s0 = side * (x0 / 1.32)
            s1 = side * (x1 / 1.32)

            fl0 = (side * x0, th0, zl0, s0, 0.15)
            fl1 = (side * x1, th1, zl1, s1, 0.25)
            ft0 = (side * x0, -th0 * 0.4, zt0, s0, 0.85)
            ft1 = (side * x1, -th1 * 0.4, zt1, s1, 0.95)
            _add_quad(verts, fl0, fl1, ft1, ft0)

        # Slotted primary wingtip feathers (5 finger-feathers at outer edge)
        base_x, base_zl, base_zt, _ = wing_stations[-1]
        num_primaries = 5
        for p in range(num_primaries):
            u0 = p / num_primaries
            u1 = (p + 0.88) / num_primaries
            z_root_a = base_zl + (base_zt - base_zl) * u0
            z_root_b = base_zl + (base_zt - base_zl) * u1
            tip_reach = 0.30 - 0.045 * p
            tip_sweep = -0.05 - 0.10 * p
            tip_x = base_x + tip_reach
            tip_z = 0.5 * (z_root_a + z_root_b) + tip_sweep

            s_base = side * (base_x / 1.28)
            s_tip = side * min(1.0, tip_x / 1.28)

            pa = (side * base_x, 0.005, z_root_a, s_base, 0.65)
            pb = (side * base_x, -0.005, z_root_b, s_base, 0.90)
            pt = (side * tip_x, 0.002, tip_z, s_tip, 1.0)
            _add_tri(verts, pa, pt, pb)

    return np.asarray(verts, dtype=np.float32)


def build_feather_mesh() -> np.ndarray:
    """Build a slightly curved, tapered 3D crow feather mesh."""
    verts: list[list[float]] = []
    # (z_pos, half_width, arch_y)
    profile = [
        (-0.55, 0.006, 0.030),  # quill base
        (-0.30, 0.068, 0.015),
        (0.00, 0.095, 0.000),
        (0.28, 0.082, 0.012),
        (0.48, 0.042, 0.028),
        (0.58, 0.004, 0.036),  # rounded tip
    ]
    for i in range(len(profile) - 1):
        z0, w0, y0 = profile[i]
        z1, w1, y1 = profile[i + 1]
        _add_quad(
            verts,
            (-w0, y0, z0, 0.0, 0.0),
            (w0, y0, z0, 0.0, 0.0),
            (w1, y1, z1, 0.0, 0.0),
            (-w1, y1, z1, 0.0, 0.0),
        )
    return np.asarray(verts, dtype=np.float32)
