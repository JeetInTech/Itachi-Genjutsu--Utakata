"""Main application loop: threaded webcam capture, MediaPipe tracking, GPU rendering, and OBS Virtual Camera."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
import pyvirtualcam

from .audio import VANISH_CROW_DELAY, SoundEngine
from .effects import CrowSwarm, EffectState
from .renderer import QUALITY_PRESETS, Renderer
from .vision import AsyncHandSeal, EyeInfo, EyeTracker, HandSeal, HandSealState, Segmenter


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _pulse(t: float, start: float, peak: float, end: float) -> float:
    if t <= start or t >= end:
        return 0.0
    if t <= peak:
        return _smoothstep(start, peak, t)
    return 1.0 - _smoothstep(peak, end, t)


class WebcamStream:
    """Background reader thread so webcam I/O never blocks rendering."""

    def __init__(self, index: int, width: int, height: int, fps: int) -> None:
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open webcam index {index}")

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)

        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.cap.release()
            raise RuntimeError(f"Webcam {index} opened but returned no frames")

        self.actual_h, self.actual_w = frame.shape[:2]
        self._lock = threading.Lock()
        self._frame = frame
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.005)

    def read(self) -> np.ndarray:
        with self._lock:
            return self._frame.copy()

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


@dataclass
class AppConfig:
    camera: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    quality: str = "high"
    use_vcam: bool = True
    use_sound: bool = True
    mirror: bool = True
    bg_delay: float = 2.5
    preview: bool = True
    fullscreen: bool = True


def _draw_preview_hud(
    bgr: np.ndarray,
    top_note: str | None,
    fps_val: float,
    vcam_active: bool,
    mirror_on: bool,
    sound_on: bool,
    eyes_on: bool,
) -> np.ndarray:
    """Draw compact top bar on local preview window only (no bottom text, never sent to virtual camera)."""
    out = bgr.copy()
    h, w = out.shape[:2]

    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 34), (12, 12, 14), -1)
    cv2.addWeighted(overlay, 0.55, out, 0.45, 0.0, dst=out)

    vcam_label = "VCAM: ON" if vcam_active else "VCAM: OFF"
    top_left = f"{vcam_label}  |  {fps_val:4.1f} FPS"
    if top_note:
        top_left += f"  |  {top_note}"
    cv2.putText(out, top_left, (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 215), 1, cv2.LINE_AA)

    hints = (
        f"[V] Vanish  [B] Bg  [E] Sharingan:{'ON' if eyes_on else 'AUTO'}  "
        f"[M] Mirror:{'ON' if mirror_on else 'OFF'}  [S] Sound:{'ON' if sound_on else 'OFF'}  [F] Full  [Q] Quit"
    )
    (tw, _), _ = cv2.getTextSize(hints, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
    cv2.putText(out, hints, (max(14, w - tw - 14), 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 190, 200), 1, cv2.LINE_AA)
    return out


def _fit_frame(bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    if bgr.shape[1] == width and bgr.shape[0] == height:
        return bgr
    return cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)


def run_app(cfg: AppConfig) -> int:
    q = QUALITY_PRESETS[cfg.quality]
    cam = WebcamStream(cfg.camera, cfg.width, cfg.height, cfg.fps)
    print(f"[Itachi] Webcam {cfg.camera}: {cam.actual_w}x{cam.actual_h} -> {cfg.width}x{cfg.height}")

    renderer = Renderer(cfg.width, cfg.height, q.supersample, q.msaa, q.motion_samples)
    print(f"[Itachi] GPU: {renderer.ctx.info.get('GL_RENDERER', 'OpenGL')}")

    segmenter = Segmenter()
    hand_seal = AsyncHandSeal()
    eye_tracker = EyeTracker()
    sound = SoundEngine(enabled=cfg.use_sound)
    print(f"[Itachi] Audio: {sound.device_name}")
    swarm = CrowSwarm(aspect=cfg.width / cfg.height)

    vcam: pyvirtualcam.Camera | None = None
    if cfg.use_vcam:
        try:
            vcam = pyvirtualcam.Camera(width=cfg.width, height=cfg.height, fps=cfg.fps, backend="obs")
            print(f"[Itachi] Virtual camera started ({vcam.device})")
        except Exception as exc:
            print(f"[Itachi] Warning: could not start OBS Virtual Camera ({exc}). Running preview only.")
            vcam = None

    mirror = cfg.mirror
    fullscreen = cfg.fullscreen
    always_sharingan = False
    state = EffectState.VISIBLE
    state_t0 = time.perf_counter()

    # Background capture state
    capturing_bg = True
    bg_start_t = time.perf_counter()
    bg_accum: np.ndarray | None = None
    bg_samples = 0
    bg_ready = False
    bg_had_person = False
    print(f"[Itachi] Step out of frame for {cfg.bg_delay:.1f}s to capture clean background (or press 'c' now)...")

    last_mask = np.zeros((144, 256), dtype=np.float32)
    last_eyes: tuple[EyeInfo, EyeInfo] = (EyeInfo(), EyeInfo())
    sharingan_smooth = 0.0
    prev_sharingan_sound = False
    vanish_burst_started = False
    frame_idx = 0
    fps_smooth = float(cfg.fps)
    last_frame_t = time.perf_counter()
    win_name = "CrowVanishCam"
    if cfg.preview:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        if fullscreen:
            cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        while True:
            now = time.perf_counter()
            dt = max(1e-4, now - last_frame_t)
            last_frame_t = now
            fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / dt)
            ts_ms = int(now * 1000)
            frame_idx += 1

            bgr = _fit_frame(cam.read(), cfg.width, cfg.height)
            if mirror:
                bgr = cv2.flip(bgr, 1)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb_hand = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_LINEAR)
            rgb_face = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_LINEAR)

            # Background plate capture sequence
            capture_progress: float | None = None
            if capturing_bg:
                elapsed_bg = now - bg_start_t
                capture_progress = min(1.0, elapsed_bg / max(cfg.bg_delay, 0.1))
                if elapsed_bg >= max(0.0, cfg.bg_delay - 0.55):
                    if bg_accum is None:
                        bg_accum = rgb.astype(np.float32)
                    else:
                        bg_accum += rgb.astype(np.float32)
                    bg_samples += 1
                if elapsed_bg >= cfg.bg_delay and bg_samples > 0:
                    plate = np.clip(bg_accum / bg_samples, 0, 255).astype(np.uint8)
                    renderer.upload_plate(plate)
                    _, bg_cov = segmenter.segment(plate, ts_ms + 1)
                    bg_had_person = bg_cov > 0.08
                    capturing_bg = False
                    bg_ready = True
                    bg_accum = None
                    bg_samples = 0
                    if bg_had_person:
                        print("[Itachi] Warning: you were still in frame! Press 'b' and step out for an empty background.")
                    else:
                        print("[Itachi] Background ready. Step in and join hands at chest (or press 'v') to vanish.")

            seal = hand_seal.submit_and_read(rgb_hand)

            # Vision tracking: skip heavy segmentation when idle; run face tracking when Sharingan is active
            if state == EffectState.VANISHING or state == EffectState.REAPPEARING:
                last_mask, _ = segmenter.segment(rgb, ts_ms)
                last_eyes = eye_tracker.track(rgb_face, ts_ms)
            elif state == EffectState.VISIBLE:
                if frame_idx % 3 == 1:
                    last_mask, _ = segmenter.segment(rgb, ts_ms)
                if always_sharingan or seal.forming or sharingan_smooth > 0.02:
                    last_eyes = eye_tracker.track(rgb_face, ts_ms)
            elif frame_idx % 6 == 0:
                last_mask, _ = segmenter.segment(rgb, ts_ms)

            # Handle trigger (hand seal or keyboard 'v')
            manual_toggle = False
            key = cv2.waitKey(1) & 0xFF if cfg.preview else 255
            if key in (ord("q"), 27):
                break
            elif key == ord("v"):
                manual_toggle = True
            elif key == ord("b"):
                capturing_bg = True
                bg_start_t = now
                bg_accum = None
                bg_samples = 0
                print(f"[Itachi] New background: step out of frame for {cfg.bg_delay:.1f}s...")
            elif key == ord("c") and capturing_bg:
                renderer.upload_plate(rgb)
                _, bg_cov = segmenter.segment(rgb, ts_ms + 1)
                bg_had_person = bg_cov > 0.08
                capturing_bg = False
                bg_ready = True
                bg_accum = None
                bg_samples = 0
                if bg_had_person:
                    print("[Itachi] Warning: you were in frame! Press 'b' and step out for an empty background.")
                else:
                    print("[Itachi] Background captured immediately.")
            elif key == ord("m"):
                mirror = not mirror
            elif key == ord("e"):
                always_sharingan = not always_sharingan
                if always_sharingan:
                    sound.play("sharingan")
            elif key == ord("s"):
                sound.enabled = not sound.enabled
            elif key == ord("f") and cfg.preview:
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    win_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )

            # Ensure a fallback plate exists before first capture completes
            if not bg_ready and frame_idx == 1:
                renderer.upload_plate(rgb)

            # State transitions
            if (seal.triggered or manual_toggle) and not capturing_bg:
                if state == EffectState.VISIBLE:
                    state = EffectState.VANISHING
                    state_t0 = now
                    vanish_burst_started = False
                    swarm.mode = "idle"
                    sound.play("vanish")
                    print("[Itachi] Mangekyou Sharingan... (Vanishing)")
                elif state == EffectState.INVISIBLE:
                    # Capture latest silhouette mask for accurate inward convergence
                    last_mask, _ = segmenter.segment(rgb, ts_ms)
                    last_eyes = eye_tracker.track(rgb_face, ts_ms)
                    state = EffectState.REAPPEARING
                    state_t0 = now
                    swarm.trigger_reappear(last_mask, int(q.num_crows * 1.25), q.num_feathers)
                    sound.play("reappear")
                    print("[Itachi] The crows gather... (Reappearing)")

            # Compute animation shader uniforms
            t_state = now - state_t0
            dissolve = 0.0
            ink_sil = 0.0
            ink_sweep = 0.0
            tsukuyomi = 0.0
            genjutsu_grade = 0.0
            target_sharingan = 1.0 if (always_sharingan or seal.forming) else 0.0
            swarm_time = 0.0

            if state == EffectState.VISIBLE:
                if seal.forming and not prev_sharingan_sound and not always_sharingan:
                    sound.play("sharingan")
                    prev_sharingan_sound = True
                elif not seal.forming:
                    prev_sharingan_sound = False
            elif state == EffectState.VANISHING:
                if t_state < VANISH_CROW_DELAY:
                    # 1) Dialog plays ("Mangekyou Sharingan") -> 2) Sharingan "cheng" hits (~1.80s) before disappearing
                    target_sharingan = 1.0
                    tsukuyomi = 0.32 * _pulse(t_state, 1.80, 1.88, 2.15)
                    genjutsu_grade = 0.42 * _smoothstep(1.75, VANISH_CROW_DELAY, t_state)
                else:
                    if not vanish_burst_started:
                        swarm.trigger_vanish(last_mask, q.num_crows, q.num_feathers)
                        vanish_burst_started = True
                    t_vanish = t_state - VANISH_CROW_DELAY
                    swarm_time = t_vanish
                    tsukuyomi = _pulse(t_vanish, 0.0, 0.055, 0.24)
                    ink_sil = _smoothstep(0.01, 0.16, t_vanish)
                    dissolve = _smoothstep(0.06, 0.55, t_vanish)
                    genjutsu_grade = 0.85 * (1.0 - _smoothstep(0.30, 1.85, t_vanish))
                    target_sharingan = 1.0 if t_vanish < 0.28 else 0.0
                    if t_vanish >= swarm.duration:
                        state = EffectState.INVISIBLE
                        swarm.mode = "idle"
            elif state == EffectState.INVISIBLE:
                dissolve = 1.0
                target_sharingan = 0.0
                prev_sharingan_sound = False
            elif state == EffectState.REAPPEARING:
                swarm_time = t_state
                # Phase 1..2: Crows cluster & stick together -> black crow-ink silhouette solidifies (0.58..0.95s)
                dissolve = 1.0 - _smoothstep(0.58, 0.96, t_state)
                ink_sil = _smoothstep(0.50, 0.72, t_state)
                # Phase 3: Head/face melts out of the black crow-ink first, shoulders/chest clear last (0.92..1.52s)
                ink_sweep = _smoothstep(0.92, 1.52, t_state)
                tsukuyomi = 0.0
                genjutsu_grade = 0.72 * _smoothstep(0.0, 0.25, t_state) * (1.0 - _smoothstep(1.15, 1.88, t_state))
                # Sharingan eyes ignite inside the dark crow silhouette at 0.78s and fade cleanly after reveal
                target_sharingan = 1.0 if 0.78 <= t_state <= 1.72 else (1.0 if always_sharingan else 0.0)
                if t_state >= swarm.duration:
                    state = EffectState.VISIBLE
                    swarm.mode = "idle"

            sharingan_smooth += (target_sharingan - sharingan_smooth) * min(1.0, dt * 14.0)

            renderer.upload_live(rgb, last_mask)
            out_rgb = renderer.render(
                now=now,
                dissolve=dissolve,
                ink_silhouette=ink_sil,
                tsukuyomi_flash=tsukuyomi,
                genjutsu_grade=genjutsu_grade,
                sharingan_intensity=sharingan_smooth,
                eyes=last_eyes,
                swarm=swarm if swarm.mode != "idle" else None,
                swarm_time=swarm_time,
                ink_sweep=ink_sweep,
            )

            # Send clean frame (no HUD) to OBS Virtual Camera
            if vcam is not None:
                vcam.send(out_rgb)
                vcam.sleep_until_next_frame()

            # Preview window (no bottom text)
            if cfg.preview:
                top_note: str | None = None
                if capturing_bg:
                    rem = max(0.0, cfg.bg_delay - (now - bg_start_t))
                    top_note = f"CAPTURING BG ({rem:.1f}s) - press 'c' now"
                elif bg_had_person and state == EffectState.VISIBLE:
                    top_note = "BG HAS PERSON - press 'b' & step out"

                out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
                hud_bgr = _draw_preview_hud(
                    out_bgr,
                    top_note=top_note,
                    fps_val=fps_smooth,
                    vcam_active=(vcam is not None),
                    mirror_on=mirror,
                    sound_on=sound.enabled,
                    eyes_on=always_sharingan,
                )
                cv2.imshow(win_name, hud_bgr)
                if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        if vcam is not None:
            vcam.close()
        if cfg.preview:
            cv2.destroyAllWindows()
        sound.close()
        eye_tracker.close()
        hand_seal.close()
        segmenter.close()
        renderer.release()
        cam.release()

    return 0


def run_self_test(quality: str = "high") -> int:
    """Headless GPU, MediaPipe, and audio check without requiring a webcam."""
    q = QUALITY_PRESETS[quality]
    renderer = Renderer(1280, 720, q.supersample, q.msaa, q.motion_samples)
    print(f"[SelfTest] GPU: {renderer.ctx.info.get('GL_RENDERER', 'OpenGL')}")
    seg = Segmenter()
    hands = HandSeal()
    eyes = EyeTracker()
    sound = SoundEngine(enabled=False)
    swarm = CrowSwarm(1280 / 720)

    room = np.full((720, 1280, 3), 215, dtype=np.uint8)
    person = np.full((720, 1280, 3), 120, dtype=np.uint8)
    cv2.ellipse(person, (640, 450), (170, 260), 0, 0, 360, (40, 45, 55), -1)
    cv2.circle(person, (640, 240), 75, (190, 155, 135), -1)

    renderer.upload_plate(room)
    mask, cov = seg.segment(person, 1)
    _ = hands.detect(cv2.resize(person, (640, 360)), 1, now=1.0)
    eye_pair = eyes.track(cv2.resize(person, (640, 360)), 1)
    renderer.upload_live(person, mask)

    swarm.trigger_vanish(mask, q.num_crows, q.num_feathers)
    for t in (0.05, 0.25, 0.65, 1.4):
        frame = renderer.render(t, min(1.0, t * 2.0), 0.7, 0.2 if t < 0.2 else 0.0, 0.6, 1.0, eye_pair, swarm, t)
        assert frame.shape == (720, 1280, 3) and frame.dtype == np.uint8

    swarm.trigger_reappear(mask, q.num_crows, q.num_feathers)
    for t in (0.2, 0.85, 1.15):
        frame = renderer.render(t, 0.5, 0.5, 0.3, 0.5, 1.0, eye_pair, swarm, t)
        assert frame.shape == (720, 1280, 3) and frame.dtype == np.uint8

    sound.close()
    eyes.close()
    hands.close()
    seg.close()
    renderer.release()
    print(f"[SelfTest] Passed (mask coverage={cov:.3f}, preset={q.name})")
    return 0
