"""ModernGL GPU renderer: Sharingan iris glow, Tsukuyomi flash, organic dissolve, and motion-blurred 3D crows."""

from __future__ import annotations

import math
from dataclasses import dataclass
import moderngl
import numpy as np

from .crow_mesh import build_crow_mesh, build_feather_mesh
from .effects import CrowSwarm
from .vision import EyeInfo


@dataclass(frozen=True)
class QualityPreset:
    name: str
    supersample: float
    msaa: int
    motion_samples: int
    num_crows: int
    num_feathers: int


QUALITY_PRESETS = {
    "low": QualityPreset("low", supersample=1.0, msaa=0, motion_samples=4, num_crows=64, num_feathers=72),
    "medium": QualityPreset("medium", supersample=1.0, msaa=0, motion_samples=7, num_crows=84, num_feathers=96),
    "high": QualityPreset("high", supersample=1.0, msaa=0, motion_samples=10, num_crows=96, num_feathers=115),
}


_QUAD_VERT = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
    v_uv = in_pos * 0.5 + 0.5;
}
"""

_SCENE_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_live_tex;
uniform sampler2D u_plate_tex;
uniform sampler2D u_mask_tex;

uniform float u_time;
uniform float u_dissolve;          // 0 = person visible, 1 = clean background
uniform float u_ink_silhouette;    // 0 = normal person, 1 = dark crow-ink silhouette
uniform float u_ink_sweep;         // 0 = uniform ink, 0..1 = top-down head-first reveal sweep
uniform float u_tsukuyomi_flash;   // 0..1 dramatic red/charcoal genjutsu pulse
uniform float u_genjutsu_grade;    // 0..1 desaturated crimson-tinted vignette
uniform float u_sharingan;         // 0..1 Sharingan iris glow intensity
uniform float u_aspect;

uniform vec4 u_eye_l;        // (cx, cy, r, valid) in camera top-down UV
uniform vec4 u_eye_l_bounds; // (top_y, bot_y, left_x, right_x)
uniform vec4 u_eye_r;
uniform vec4 u_eye_r_bounds;

float hash_2d(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float value_noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash_2d(i + vec2(0.0, 0.0)), hash_2d(i + vec2(1.0, 0.0)), u.x),
        mix(hash_2d(i + vec2(0.0, 1.0)), hash_2d(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; ++i) {
        v += a * value_noise(p);
        p = p * 2.05 + vec2(13.1, 7.7);
        a *= 0.5;
    }
    return v;
}

vec3 apply_sharingan(vec3 col, vec2 cam_uv, vec4 eye, vec4 bounds, float strength) {
    if (eye.w < 0.5 || strength <= 0.005) return col;

    vec2 delta = cam_uv - eye.xy;
    delta.x *= u_aspect;
    float r = eye.z * u_aspect;
    float dist = length(delta);

    // Soft eyelid clipping mask in camera UV space
    float lid_y = smoothstep(bounds.x - 0.004, bounds.x + 0.005, cam_uv.y)
                * (1.0 - smoothstep(bounds.y - 0.005, bounds.y + 0.004, cam_uv.y));
    float lid_x = smoothstep(bounds.z - 0.004, bounds.z + 0.006, cam_uv.x)
                * (1.0 - smoothstep(bounds.w - 0.006, bounds.w + 0.004, cam_uv.x));
    float lid_clip = lid_y * lid_x;

    // Subtle outer crimson aura even around sclera edge
    float aura = exp(- (dist * dist) / max(r * r * 3.8, 1e-6)) * 0.45 * lid_clip * strength;
    col += vec3(0.75, 0.03, 0.05) * aura;

    float iris_mask = (1.0 - smoothstep(r * 0.85, r * 1.12, dist)) * lid_clip * strength;
    if (iris_mask <= 0.001) return col;

    float rn = dist / max(r, 1e-5);
    float ang = atan(delta.y, delta.x) + u_time * 3.2;

    // Crimson iris gradient
    vec3 sharingan = mix(vec3(0.96, 0.08, 0.10), vec3(0.55, 0.01, 0.03), smoothstep(0.25, 0.95, rn));

    // Outer limbal ring & inner tomoe ring
    float outer_ring = smoothstep(0.84, 0.96, rn);
    float mid_ring = exp(-pow((rn - 0.56) / 0.06, 2.0));
    float pupil = 1.0 - smoothstep(0.18, 0.27, rn);

    // 3 rotating tomoe commas
    float tomoe = 0.0;
    for (int k = 0; k < 3; ++k) {
        float a = ang + float(k) * 2.0943951;
        vec2 tpos = vec2(cos(a), sin(a)) * (0.56 * r);
        float td = length(delta - tpos) / max(r, 1e-5);
        tomoe = max(tomoe, 1.0 - smoothstep(0.08, 0.14, td));
    }

    float dark_ink = clamp(pupil + max(outer_ring * 0.85, max(mid_ring * 0.55, tomoe * 0.9)), 0.0, 1.0);
    sharingan = mix(sharingan, vec3(0.03, 0.01, 0.01), dark_ink);

    // Subtle specular glint so eyes look alive
    float spec = exp(-pow(length(delta - vec2(-0.28, -0.28) * r) / max(r * 0.22, 1e-5), 2.0));
    sharingan += vec3(0.35, 0.22, 0.22) * spec;

    return mix(col, sharingan, iris_mask * 0.88);
}

void main() {
    // Textures are top-down (OpenCV/NumPy), while FBO is OpenGL bottom-up
    vec2 cam_uv = vec2(v_uv.x, 1.0 - v_uv.y);

    vec3 live = texture(u_live_tex, cam_uv).rgb;
    vec3 plate = texture(u_plate_tex, cam_uv).rgb;
    float raw_mask = texture(u_mask_tex, cam_uv).r;

    // Organic noise erosion on person mask during vanish/reappear;
    // when u_dissolve == 0 (VISIBLE), show 100% live webcam so moving never reveals static plate clones.
    float n = fbm(cam_uv * vec2(12.0 * u_aspect, 12.0) + vec2(0.0, u_time * 1.4));
    float eroded = raw_mask - u_dissolve * (0.65 + 0.65 * n);
    float mask_alpha = smoothstep(0.18, 0.58, eroded);
    float dissolve_active = smoothstep(0.0, 0.06, u_dissolve);
    float person_alpha = mix(1.0, mask_alpha, dissolve_active);

    // Dark crow-ink silhouette transition (masked strictly to person silhouette so background stays clean)
    float person_mask = smoothstep(0.15, 0.58, raw_mask);
    float ink_amount = clamp(u_ink_silhouette, 0.0, 1.0) * person_mask;
    if (u_ink_sweep > 0.001) {
        float melt_line = mix(-0.18, 1.25, u_ink_sweep);
        float local_clear = smoothstep(melt_line - 0.22, melt_line + 0.08, cam_uv.y + (n - 0.5) * 0.26);
        ink_amount *= local_clear;
    }
    vec3 ink_col = vec3(0.02, 0.018, 0.024) + 0.02 * live;
    vec3 person_col = mix(live, ink_col, ink_amount);

    // Apply Sharingan eyes AFTER ink darkening so crimson eyes shine through the black crow silhouette
    person_col = apply_sharingan(person_col, cam_uv, u_eye_l, u_eye_l_bounds, u_sharingan);
    person_col = apply_sharingan(person_col, cam_uv, u_eye_r, u_eye_r_bounds, u_sharingan);

    vec3 col = mix(plate, person_col, person_alpha);

    // Genjutsu color desaturation & radial vignette during crow burst
    if (u_genjutsu_grade > 0.001) {
        float lum = dot(col, vec3(0.299, 0.587, 0.114));
        vec3 moody = mix(vec3(lum) * vec3(1.04, 0.94, 0.94), col, 0.42);
        vec2 centered = v_uv * 2.0 - 1.0;
        float vig = smoothstep(0.35, 1.45, length(centered));
        moody = mix(moody, moody * vec3(0.65, 0.45, 0.48), vig * 0.65);
        col = mix(col, moody, u_genjutsu_grade);
    }

    // Tsukuyomi crimson & charcoal world flash
    if (u_tsukuyomi_flash > 0.001) {
        float lum = dot(col, vec3(0.299, 0.587, 0.114));
        // High-contrast red-and-black Tsukuyomi inversion
        float red_band = smoothstep(0.22, 0.78, lum);
        vec3 dark_tone = vec3(0.10, 0.09, 0.10) * (0.5 + 0.8 * (1.0 - lum));
        vec3 tsukuyomi = mix(vec3(0.88, 0.02, 0.03), dark_tone, red_band * 0.65);
        // Silhouetted person turns dark ink against crimson glow
        tsukuyomi = mix(tsukuyomi, vec3(0.95, 0.03, 0.04) * (0.35 + 0.65 * (1.0 - lum)), person_alpha * 0.85);
        col = mix(col, tsukuyomi, clamp(u_tsukuyomi_flash, 0.0, 1.0));
    }

    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

_CROW_VERT = """
#version 330 core
in vec3 in_pos;
in vec2 in_wing; // x = signed span [-1..1], y = flex [0..1]
in vec2 in_uv;   // plumage/feather soft-edge UV

// Per-instance attributes
in vec4 inst_pos_scale; // (px, py, pz, scale)
in vec4 inst_rot_flap;  // (yaw, pitch, roll, flap_phase)
in vec2 inst_alpha_type;// (alpha, is_feather)

uniform mat4 u_proj;

out float v_alpha;
out float v_shade;
out float v_is_feather;
out float v_depth;
out vec2 v_uv;

mat3 rot_y(float a) {
    float c = cos(a), s = sin(a);
    return mat3(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c);
}
mat3 rot_x(float a) {
    float c = cos(a), s = sin(a);
    return mat3(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c);
}
mat3 rot_z(float a) {
    float c = cos(a), s = sin(a);
    return mat3(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0);
}

void main() {
    vec3 local = in_pos;
    float span = abs(in_wing.x);
    if (inst_alpha_type.y < 0.5 && span > 0.01) {
        float side = sign(in_wing.x);
        float flap = inst_rot_flap.w;
        // Asymmetric avian wingbeat: powerful downstroke, tucked wrist on upstroke
        float beat = sin(flap) + 0.24 * sin(2.0 * flap);
        float inner_ang = beat * 0.58;
        float outer_ang = sin(flap - 0.72 * span) * 0.42 * smoothstep(0.28, 0.95, span);
        float bend = (inner_ang + outer_ang) * side;

        // Subtle wing-fold sweep back on upstroke
        float upstroke = max(0.0, beat);
        local.x -= side * 0.11 * upstroke * smoothstep(0.25, 1.0, span);
        local.z -= 0.10 * upstroke * smoothstep(0.30, 1.0, span);

        float pivot_x = side * 0.07;
        float dx = local.x - pivot_x;
        float dy = local.y;
        float c = cos(bend), s = sin(bend);
        local.x = pivot_x + dx * c - dy * s;
        local.y = dx * s + dy * c;
        local.y -= cos(flap) * 0.045 * in_wing.y * span;
    }

    mat3 R = rot_y(inst_rot_flap.x) * rot_x(inst_rot_flap.y) * rot_z(inst_rot_flap.z);
    vec3 world_offset = R * (local * inst_pos_scale.w);
    vec3 world = inst_pos_scale.xyz + world_offset;
    gl_Position = u_proj * vec4(world, 1.0);

    v_alpha = inst_alpha_type.x;
    v_is_feather = inst_alpha_type.y;
    v_depth = -world.z;
    v_uv = in_uv;

    // Iridescent raven plumage shading from top-front lighting + subtle wing curvature sheen
    float top_light = clamp(0.5 + 0.5 * normalize(world_offset + vec3(0.0, 0.2, 0.0)).y, 0.0, 1.0);
    v_shade = clamp(0.015 + 0.065 * top_light + 0.025 * (1.0 - span), 0.012, 0.115);
}
"""

_CROW_FRAG = """
#version 330 core
in float v_alpha;
in float v_shade;
in float v_is_feather;
in float v_depth;
in vec2 v_uv;
out vec4 fragColor;

void main() {
    float alpha = clamp(v_alpha, 0.0, 1.0);
    vec3 col = vec3(v_shade * 0.92, v_shade * 0.96, v_shade * 1.15);

    if (v_is_feather > 0.5) {
        // Procedural feather silhouette with natural vane width, barbs, and central quill
        float x = (v_uv.x - 0.5) * 2.0;
        float v = clamp(v_uv.y, 0.0, 1.0);
        float profile = sin(3.1415926 * pow(v, 0.72)) * (0.38 + 0.62 * smoothstep(0.0, 0.22, v));
        // Subtle feather barb notches along edge
        float notch = 0.06 * sin(v * 64.0 + abs(x) * 8.0);
        float d = abs(x) / max(profile + notch, 0.02);
        float vane = 1.0 - smoothstep(0.76, 1.0, d);
        float quill = exp(-pow(abs(x) / 0.075, 2.0)) * smoothstep(0.02, 0.15, v) * (1.0 - smoothstep(0.78, 0.98, v));
        alpha *= vane;
        col = mix(col, vec3(0.08, 0.085, 0.105), quill * 0.55);
    } else {
        // Soften feather outer edges & trailing wing fringe so silhouettes aren't sharp polygons
        float edge_x = smoothstep(0.0, 0.14, v_uv.x) * (1.0 - smoothstep(0.86, 1.0, v_uv.x));
        float edge_tip = 1.0 - smoothstep(0.84, 1.0, v_uv.y);
        alpha *= edge_x * edge_tip;
    }

    if (alpha <= 0.004) discard;

    // Gentle atmospheric depth contrast: foreground crows deep pitch black, distant slightly softer
    float depth_lift = clamp((v_depth - 1.5) * 0.018, 0.0, 0.045);
    col += vec3(depth_lift * 0.9, depth_lift * 0.9, depth_lift);

    fragColor = vec4(col, alpha);
}
"""

_ACCUM_VERT = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
    v_uv = in_pos * 0.5 + 0.5;
}
"""

_ACCUM_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;
uniform float u_weight;
void main() {
    vec4 c = texture(u_tex, v_uv);
    // Accumulate premultiplied color + coverage
    fragColor = vec4(c.rgb * c.a, c.a) * u_weight;
}
"""

_FINAL_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_scene_tex;
uniform sampler2D u_accum_tex;
uniform float u_has_crows;
uniform vec2 u_texel_size;
void main() {
    // Flip Y here so reading output_fbo yields top-down OpenCV/VirtualCam pixels directly!
    vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
    vec3 scene = texture(u_scene_tex, uv).rgb;
    if (u_has_crows > 0.5) {
        vec4 c0 = texture(u_accum_tex, uv);
        // Micro-soften semi-transparent motion trails so discrete shutter samples fuse smoothly
        vec2 off = u_texel_size * 1.6;
        vec4 blur = (
            c0 * 2.0
            + texture(u_accum_tex, uv + vec2(off.x, 0.0))
            + texture(u_accum_tex, uv - vec2(off.x, 0.0))
            + texture(u_accum_tex, uv + vec2(0.0, off.y))
            + texture(u_accum_tex, uv - vec2(0.0, off.y))
        ) / 6.0;
        float trail_mix = smoothstep(0.02, 0.25, c0.a) * (1.0 - smoothstep(0.55, 0.92, c0.a));
        vec4 crows = mix(c0, blur, trail_mix * 0.75);
        float a = clamp(crows.a, 0.0, 1.0);
        scene = scene * (1.0 - a) + crows.rgb;
    }
    fragColor = vec4(clamp(scene, 0.0, 1.0), 1.0);
}
"""


def _perspective(fov_y_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


class Renderer:
    """GPU renderer using ModernGL standalone OpenGL 3.3 Core context."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        supersample: float = 1.0,
        msaa: int = 4,
        motion_samples: int = 6,
    ) -> None:
        self.width = width
        self.height = height
        self.rw = max(1, int(round(width * supersample)))
        self.rh = max(1, int(round(height * supersample)))
        self.cw = max(1, int(round(self.rw * 0.6)))
        self.ch = max(1, int(round(self.rh * 0.6)))
        self.motion_samples = max(1, int(motion_samples))
        self.aspect = width / max(height, 1)

        self.ctx = moderngl.create_standalone_context(require=330)
        max_samples = getattr(self.ctx, "max_samples", 4)
        self.msaa = min(msaa, max_samples) if msaa > 1 else 0

        # Programs
        self.scene_prog = self.ctx.program(vertex_shader=_QUAD_VERT, fragment_shader=_SCENE_FRAG)
        self.crow_prog = self.ctx.program(vertex_shader=_CROW_VERT, fragment_shader=_CROW_FRAG)
        self.accum_prog = self.ctx.program(vertex_shader=_ACCUM_VERT, fragment_shader=_ACCUM_FRAG)
        self.final_prog = self.ctx.program(vertex_shader=_QUAD_VERT, fragment_shader=_FINAL_FRAG)

        # Fullscreen quad
        quad_data = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.quad_vbo = self.ctx.buffer(quad_data.tobytes())
        self.scene_vao = self.ctx.simple_vertex_array(self.scene_prog, self.quad_vbo, "in_pos")
        self.accum_vao = self.ctx.simple_vertex_array(self.accum_prog, self.quad_vbo, "in_pos")
        self.final_vao = self.ctx.simple_vertex_array(self.final_prog, self.quad_vbo, "in_pos")

        # Crow + feather meshes & dynamic instance buffer
        crow_verts = build_crow_mesh()
        feather_verts = build_feather_mesh()
        self.crow_vbo = self.ctx.buffer(crow_verts.tobytes())
        self.feather_vbo = self.ctx.buffer(feather_verts.tobytes())
        self.crow_vert_count = len(crow_verts)
        self.feather_vert_count = len(feather_verts)

        self.max_instances = 512
        self.inst_vbo = self.ctx.buffer(reserve=self.max_instances * 10 * 4)

        self.crow_vao = self.ctx.vertex_array(
            self.crow_prog,
            [
                (self.crow_vbo, "3f 2f 2f", "in_pos", "in_wing", "in_uv"),
                (self.inst_vbo, "4f 4f 2f /i", "inst_pos_scale", "inst_rot_flap", "inst_alpha_type"),
            ],
        )
        self.feather_vao = self.ctx.vertex_array(
            self.crow_prog,
            [
                (self.feather_vbo, "3f 2f 2f", "in_pos", "in_wing", "in_uv"),
                (self.inst_vbo, "4f 4f 2f /i", "inst_pos_scale", "inst_rot_flap", "inst_alpha_type"),
            ],
        )

        # Input textures (uploaded dynamically when dimensions known)
        self.live_tex: moderngl.Texture | None = None
        self.plate_tex: moderngl.Texture | None = None
        self.mask_tex: moderngl.Texture | None = None

        # Render targets
        self.scene_tex = self.ctx.texture((self.rw, self.rh), 4)
        self.scene_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.scene_fbo = self.ctx.framebuffer(color_attachments=[self.scene_tex])

        self.crow_resolve_tex = self.ctx.texture((self.cw, self.ch), 4)
        self.crow_resolve_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.crow_resolve_fbo = self.ctx.framebuffer(color_attachments=[self.crow_resolve_tex])

        if self.msaa > 1:
            msaa_color = self.ctx.renderbuffer((self.cw, self.ch), 4, samples=self.msaa)
            msaa_depth = self.ctx.depth_renderbuffer((self.cw, self.ch), samples=self.msaa)
            self.crow_draw_fbo = self.ctx.framebuffer(color_attachments=[msaa_color], depth_attachment=msaa_depth)
        else:
            crow_depth = self.ctx.depth_renderbuffer((self.cw, self.ch))
            self.crow_draw_fbo = self.ctx.framebuffer(
                color_attachments=[self.crow_resolve_tex], depth_attachment=crow_depth
            )

        self.accum_tex = self.ctx.texture((self.cw, self.ch), 4, dtype="f2")
        self.accum_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.accum_fbo = self.ctx.framebuffer(color_attachments=[self.accum_tex])

        self.out_tex = self.ctx.texture((self.width, self.height), 3)
        self.out_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.out_fbo = self.ctx.framebuffer(color_attachments=[self.out_tex])

        # Projection matrix (OpenGL column-major expects transpose of numpy row-major)
        proj = _perspective(52.0, self.aspect, 0.15, 30.0)
        self.crow_prog["u_proj"].write(proj.T.tobytes())

        # Initialize default 1x1 black textures so shaders always have valid bindings
        dummy_rgb = np.zeros((1, 1, 3), dtype=np.uint8)
        dummy_r = np.zeros((1, 1), dtype=np.float32)
        self._ensure_live_tex(1, 1)
        self._ensure_plate_tex(1, 1)
        self._ensure_mask_tex(1, 1)
        self.live_tex.write(dummy_rgb.tobytes())
        self.plate_tex.write(dummy_rgb.tobytes())
        self.mask_tex.write(dummy_r.tobytes())

    def _ensure_live_tex(self, w: int, h: int) -> None:
        if self.live_tex is None or self.live_tex.size != (w, h):
            if self.live_tex is not None:
                self.live_tex.release()
            self.live_tex = self.ctx.texture((w, h), 3)
            self.live_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.live_tex.swizzle = "RGB1"

    def _ensure_plate_tex(self, w: int, h: int) -> None:
        if self.plate_tex is None or self.plate_tex.size != (w, h):
            if self.plate_tex is not None:
                self.plate_tex.release()
            self.plate_tex = self.ctx.texture((w, h), 3)
            self.plate_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

    def _ensure_mask_tex(self, w: int, h: int) -> None:
        if self.mask_tex is None or self.mask_tex.size != (w, h):
            if self.mask_tex is not None:
                self.mask_tex.release()
            self.mask_tex = self.ctx.texture((w, h), 1, dtype="f4")
            self.mask_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

    def upload_plate(self, plate_rgb: np.ndarray) -> None:
        h, w = plate_rgb.shape[:2]
        self._ensure_plate_tex(w, h)
        self.plate_tex.write(np.ascontiguousarray(plate_rgb).tobytes())

    def upload_live(self, live_rgb: np.ndarray, mask: np.ndarray | None = None) -> None:
        h, w = live_rgb.shape[:2]
        self._ensure_live_tex(w, h)
        self.live_tex.write(np.ascontiguousarray(live_rgb).tobytes())
        if mask is not None:
            mh, mw = mask.shape[:2]
            self._ensure_mask_tex(mw, mh)
            self.mask_tex.write(np.ascontiguousarray(mask, dtype=np.float32).tobytes())

    def _draw_instances(self, vao: moderngl.VertexArray, instances: np.ndarray) -> None:
        count = min(len(instances), self.max_instances)
        if count <= 0:
            return
        self.inst_vbo.write(np.ascontiguousarray(instances[:count], dtype=np.float32).tobytes())
        vao.render(moderngl.TRIANGLES, instances=count)

    def render(
        self,
        now: float,
        dissolve: float,
        ink_silhouette: float,
        tsukuyomi_flash: float,
        genjutsu_grade: float,
        sharingan_intensity: float,
        eyes: tuple[EyeInfo, EyeInfo],
        swarm: CrowSwarm | None,
        swarm_time: float,
        ink_sweep: float = 0.0,
        shutter_seconds: float = 0.012,
    ) -> np.ndarray:
        # 1. Scene pass (room + dissolve + Sharingan + Tsukuyomi)
        self.scene_fbo.use()
        self.ctx.viewport = (0, 0, self.rw, self.rh)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)

        self.live_tex.use(0)
        self.plate_tex.use(1)
        self.mask_tex.use(2)
        self.scene_prog["u_live_tex"].value = 0
        self.scene_prog["u_plate_tex"].value = 1
        self.scene_prog["u_mask_tex"].value = 2
        self.scene_prog["u_time"].value = float(now)
        self.scene_prog["u_dissolve"].value = float(dissolve)
        self.scene_prog["u_ink_silhouette"].value = float(ink_silhouette)
        self.scene_prog["u_ink_sweep"].value = float(ink_sweep)
        self.scene_prog["u_tsukuyomi_flash"].value = float(tsukuyomi_flash)
        self.scene_prog["u_genjutsu_grade"].value = float(genjutsu_grade)
        self.scene_prog["u_sharingan"].value = float(sharingan_intensity)
        self.scene_prog["u_aspect"].value = float(self.aspect)

        el, er = eyes
        self.scene_prog["u_eye_l"].value = (el.cx, el.cy, el.radius, 1.0 if el.valid else 0.0)
        self.scene_prog["u_eye_l_bounds"].value = (el.top_y, el.bottom_y, el.left_x, el.right_x)
        self.scene_prog["u_eye_r"].value = (er.cx, er.cy, er.radius, 1.0 if er.valid else 0.0)
        self.scene_prog["u_eye_r_bounds"].value = (er.top_y, er.bottom_y, er.left_x, er.right_x)
        self.scene_vao.render(moderngl.TRIANGLE_STRIP)

        # 2. Crow + Feather pass with multi-sample shutter motion blur
        has_crows = False
        if swarm is not None and swarm.mode != "idle":
            samples = self.motion_samples
            weight = 1.0 / samples
            self.accum_fbo.use()
            self.ctx.clear(0.0, 0.0, 0.0, 0.0)

            for s in range(samples):
                frac = s / max(samples - 1, 1) if samples > 1 else 0.0
                t_sub = max(0.0, swarm_time - shutter_seconds * frac)
                crows, feathers = swarm.sample_at(t_sub)
                if len(crows) == 0 and len(feathers) == 0:
                    continue
                has_crows = True

                self.crow_draw_fbo.use()
                self.ctx.viewport = (0, 0, self.cw, self.ch)
                self.ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
                self.ctx.enable(moderngl.DEPTH_TEST)
                self.ctx.disable(moderngl.CULL_FACE)
                self.ctx.enable(moderngl.BLEND)
                self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

                if len(crows) > 0:
                    self._draw_instances(self.crow_vao, crows)
                if len(feathers) > 0:
                    self._draw_instances(self.feather_vao, feathers)

                if self.msaa > 1:
                    self.ctx.copy_framebuffer(self.crow_resolve_fbo, self.crow_draw_fbo)

                self.accum_fbo.use()
                self.ctx.viewport = (0, 0, self.cw, self.ch)
                self.ctx.disable(moderngl.DEPTH_TEST)
                self.ctx.enable(moderngl.BLEND)
                self.ctx.blend_func = (moderngl.ONE, moderngl.ONE)
                self.crow_resolve_tex.use(0)
                self.accum_prog["u_tex"].value = 0
                self.accum_prog["u_weight"].value = weight
                self.accum_vao.render(moderngl.TRIANGLE_STRIP)

        # 3. Final composite + Y-flip into output_fbo
        self.out_fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)
        self.scene_tex.use(0)
        self.accum_tex.use(1)
        self.final_prog["u_scene_tex"].value = 0
        self.final_prog["u_accum_tex"].value = 1
        self.final_prog["u_has_crows"].value = 1.0 if has_crows else 0.0
        self.final_prog["u_texel_size"].value = (1.0 / self.cw, 1.0 / self.ch)
        self.final_vao.render(moderngl.TRIANGLE_STRIP)

        raw = self.out_fbo.read(components=3, alignment=1)
        return np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))

    def release(self) -> None:
        self.ctx.release()
