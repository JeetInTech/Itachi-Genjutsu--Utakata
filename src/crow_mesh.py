"""High-detail 3D articulated crow and textured feather meshes for realistic avian rendering."""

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
    Build a smooth, organically curved 3D crow mesh with feather UVs.

    Vertex layout: (px, py, pz, wing_side, wing_flex, u_tex, v_tex) -> float32[N, 7]
      - +z is forward (beak), -z is backward (tail), +x is right wing, +y is up.
      - wing_side in [-1, 1]: 0 for body/head/tail, +/-span for wings.
      - wing_flex in [0, 1]: trailing-edge / tip flexibility factor.
      - (u_tex, v_tex): [0, 1]^2 plumage / feather soft-edge UV.
        For body/core vertices v_tex=0.5 (solid); for feather tips/edges u_tex/v_tex -> 0 or 1.
    """
    verts: list[list[float]] = []

    # 1. Smoothly contoured fuselage, neck, rounded head, and curved crow beak
    # (z, half_width, y_top, y_bot)
    torso_rings = [
        (0.47, 0.002, 0.004, -0.005),  # hooked crow beak tip
        (0.39, 0.016, 0.024, -0.012),  # mid beak
        (0.32, 0.036, 0.044, -0.020),  # beak base / cere
        (0.26, 0.056, 0.068, -0.034),  # forehead / crown
        (0.19, 0.068, 0.072, -0.048),  # back of head
        (0.12, 0.088, 0.074, -0.064),  # compact crow neck
        (0.05, 0.112, 0.074, -0.076),  # chest / shoulder
        (-0.03, 0.112, 0.068, -0.076), # breast
        (-0.12, 0.090, 0.050, -0.056), # belly
        (-0.21, 0.060, 0.030, -0.030), # rump
        (-0.28, 0.044, 0.020, -0.016), # tail root
    ]

    for i in range(len(torso_rings) - 1):
        z0, w0, yt0, yb0 = torso_rings[i]
        z1, w1, yt1, yb1 = torso_rings[i + 1]
        # 8-sided rounded cross-section
        pts0 = []
        pts1 = []
        for k in range(8):
            ang = (k / 8.0) * 2.0 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            y0 = sa * (yt0 if sa >= 0 else -yb0)
            y1 = sa * (yt1 if sa >= 0 else -yb1)
            pts0.append((ca * w0, y0, z0, 0.0, 0.0, 0.5, 0.5))
            pts1.append((ca * w1, y1, z1, 0.0, 0.0, 0.5, 0.5))
        for k in range(8):
            kn = (k + 1) % 8
            _add_quad(verts, pts0[k], pts0[kn], pts1[kn], pts1[k])

    # 2. Overlapping rounded crow tail fan (7 feathers with curved tips)
    num_tail = 7
    tail_root_z = -0.26
    for i in range(num_tail):
        frac = (i / (num_tail - 1)) - 0.5  # -0.5..+0.5
        ang = frac * 0.68
        ang_l = ang - 0.095
        ang_r = ang + 0.095
        r0 = 0.035
        r_len = 0.46 * (1.0 - 0.18 * (frac * 2.0) ** 2)
        for seg in range(3):
            t0 = seg / 3.0
            t1 = (seg + 1) / 3.0
            ra = r0 + (r_len - r0) * t0
            rb = r0 + (r_len - r0) * t1
            wa = 1.0 - 0.35 * (t0 ** 2)
            wb = 1.0 - 0.55 * (t1 ** 2)
            am = 0.5 * (ang_l + ang_r)
            hl = 0.5 * (ang_r - ang_l)
            al0, ar0 = am - hl * wa, am + hl * wa
            al1, ar1 = am - hl * wb, am + hl * wb

            p0l = (math.sin(al0) * ra, 0.008 - 0.015 * t0, tail_root_z - math.cos(al0) * ra, 0.0, 0.25 * t0, 0.12, 0.5 + 0.5 * t0)
            p0r = (math.sin(ar0) * ra, 0.008 - 0.015 * t0, tail_root_z - math.cos(ar0) * ra, 0.0, 0.25 * t0, 0.88, 0.5 + 0.5 * t0)
            p1l = (math.sin(al1) * rb, 0.008 - 0.015 * t1, tail_root_z - math.cos(al1) * rb, 0.0, 0.25 * t1, 0.10, 0.5 + 0.5 * t1)
            p1r = (math.sin(ar1) * rb, 0.008 - 0.015 * t1, tail_root_z - math.cos(ar1) * rb, 0.0, 0.25 * t1, 0.90, 0.5 + 0.5 * t1)
            _add_quad(verts, p0l, p0r, p1r, p1l)

    # 3. Smoothly curved 12-station avian wings (left = -1, right = +1)
    # (span_x, z_lead, z_trail, camber_y)
    wing_stations = [
        (0.07, 0.15, -0.15, 0.020),
        (0.18, 0.18, -0.17, 0.025),
        (0.30, 0.21, -0.19, 0.028),
        (0.42, 0.23, -0.21, 0.026),
        (0.54, 0.24, -0.22, 0.022),  # wrist joint
        (0.66, 0.22, -0.23, 0.018),
        (0.78, 0.18, -0.23, 0.014),
        (0.90, 0.12, -0.22, 0.010),
        (1.00, 0.05, -0.20, 0.007),
    ]
    max_span = 1.32

    for side in (-1.0, 1.0):
        for i in range(len(wing_stations) - 1):
            x0, zl0, zt0, cam0 = wing_stations[i]
            x1, zl1, zt1, cam1 = wing_stations[i + 1]
            s0 = side * (x0 / max_span)
            s1 = side * (x1 / max_span)

            # 3 chordwise strips per station for natural airfoil camber & soft trailing edge
            for ch in range(3):
                c0 = ch / 3.0
                c1 = (ch + 1) / 3.0
                z0a = zl0 + (zt0 - zl0) * c0
                z0b = zl0 + (zt0 - zl0) * c1
                z1a = zl1 + (zt1 - zl1) * c0
                z1b = zl1 + (zt1 - zl1) * c1
                y0a = math.sin(math.pi * c0) * cam0
                y0b = math.sin(math.pi * c1) * cam0
                y1a = math.sin(math.pi * c0) * cam1
                y1b = math.sin(math.pi * c1) * cam1

                # v_tex=1.0 on trailing edge for soft feather fringe
                v0a = 0.5 + 0.5 * (c0 ** 2)
                v0b = 0.5 + 0.5 * (c1 ** 2)

                p_a0 = (side * x0, y0a, z0a, s0, c0 * 0.85, 0.5, v0a)
                p_a1 = (side * x1, y1a, z1a, s1, c0 * 0.90, 0.5, v0a)
                p_b0 = (side * x0, y0b, z0b, s0, c1 * 0.85, 0.5, v0b)
                p_b1 = (side * x1, y1b, z1b, s1, c1 * 0.90, 0.5, v0b)
                _add_quad(verts, p_a0, p_a1, p_b1, p_b0)

        # 6 rounded-tip primary flight feathers fanning smoothly from outer wing
        bx, bzl, bzt, _ = wing_stations[-1]
        num_prim = 6
        for p in range(num_prim):
            u0 = p / num_prim
            u1 = (p + 0.95) / num_prim
            zr0 = bzl + (bzt - bzl) * u0
            zr1 = bzl + (bzt - bzl) * u1
            z_mid = 0.5 * (zr0 + zr1)
            half_w = 0.5 * abs(zr1 - zr0) * 1.15

            reach = 0.30 - 0.038 * p
            sweep = -0.02 - 0.095 * p
            # 3-segment curved rounded primary feather
            for seg in range(3):
                t0 = seg / 3.0
                t1 = (seg + 1) / 3.0
                # Taper softly at tip instead of sharp point
                w0_f = math.sqrt(max(0.08, 1.0 - (t0 ** 2.2)))
                w1_f = math.sqrt(max(0.04, 1.0 - (t1 ** 2.2)))

                px0 = bx + reach * t0
                px1 = bx + reach * t1
                pz0 = z_mid + sweep * t0
                pz1 = z_mid + sweep * t1
                py0 = 0.004 * math.sin(math.pi * t0)
                py1 = 0.004 * math.sin(math.pi * t1)

                s0_f = side * min(1.0, px0 / max_span)
                s1_f = side * min(1.0, px1 / max_span)

                p0a = (side * px0, py0, pz0 + half_w * w0_f, s0_f, 0.65 + 0.35 * t0, 0.08, 0.4 + 0.6 * t0)
                p0b = (side * px0, py0, pz0 - half_w * w0_f, s0_f, 0.65 + 0.35 * t0, 0.92, 0.4 + 0.6 * t0)
                p1a = (side * px1, py1, pz1 + half_w * w1_f, s1_f, 0.65 + 0.35 * t1, 0.08, 0.4 + 0.6 * t1)
                p1b = (side * px1, py1, pz1 - half_w * w1_f, s1_f, 0.65 + 0.35 * t1, 0.92, 0.4 + 0.6 * t1)
                _add_quad(verts, p0a, p1a, p1b, p0b)

    return np.asarray(verts, dtype=np.float32)


def build_feather_mesh() -> np.ndarray:
    """Build a curved 3D feather card with full [0, 1]^2 UVs for realistic procedural feather alpha/vane."""
    verts: list[list[float]] = []
    segs = 6
    for i in range(segs):
        t0 = i / segs
        t1 = (i + 1) / segs
        z0 = -0.55 + 1.10 * t0
        z1 = -0.55 + 1.10 * t1
        # Natural feather curvature
        y0 = 0.045 * math.sin(math.pi * t0)
        y1 = 0.045 * math.sin(math.pi * t1)
        w = 0.14
        _add_quad(
            verts,
            (-w, y0, z0, 0.0, 0.0, 0.0, t0),
            (w, y0, z0, 0.0, 0.0, 1.0, t0),
            (w, y1, z1, 0.0, 0.0, 1.0, t1),
            (-w, y1, z1, 0.0, 0.0, 0.0, t1),
        )
    return np.asarray(verts, dtype=np.float32)
