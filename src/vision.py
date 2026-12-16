"""MediaPipe vision pipeline: person segmentation, hand-seal detection, and iris tracking."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


MODELS_DIR = Path(__file__).resolve().parent.parent / "assets" / "models"


@dataclass
class EyeInfo:
    """Normalized [0, 1] iris and eyelid bounds for one eye."""

    valid: bool = False
    cx: float = 0.0
    cy: float = 0.0
    radius: float = 0.0
    top_y: float = 0.0
    bottom_y: float = 0.0
    left_x: float = 0.0
    right_x: float = 0.0


@dataclass
class HandSealState:
    """Result of evaluating the two-handed Ram/Itachi chest seal."""

    forming: bool = False
    triggered: bool = False
    progress: float = 0.0
    center: tuple[float, float] = (0.5, 0.65)


class Segmenter:
    """Temporally smoothed person segmentation via MediaPipe ImageSegmenter."""

    def __init__(self, model_path: Path | None = None, infer_size: tuple[int, int] = (256, 144)) -> None:
        path = model_path or (MODELS_DIR / "selfie_segmenter.tflite")
        if not path.exists():
            raise FileNotFoundError(f"Missing segmentation model: {path}")
        options = vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self._infer_size = infer_size
        self._prev_mask: np.ndarray | None = None
        self._last_ts = -1

    def segment(self, rgb_frame: np.ndarray, ts_ms: int) -> tuple[np.ndarray, float]:
        """Return (float32 mask HxW in [0, 1], person_coverage fraction)."""
        ts_ms = max(ts_ms, self._last_ts + 1)
        self._last_ts = ts_ms

        small = cv2.resize(rgb_frame, self._infer_size, interpolation=cv2.INTER_LINEAR)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small))
        result = self._segmenter.segment_for_video(mp_img, ts_ms)
        raw = result.confidence_masks[0].numpy_view()
        if raw.ndim == 3:
            raw = raw[:, :, 0]
        mask = np.clip(raw.astype(np.float32), 0.0, 1.0)

        # Gentle spatial feather + temporal EMA to reduce edge shimmer.
        mask = cv2.GaussianBlur(mask, (5, 5), 0.0)
        if self._prev_mask is not None and self._prev_mask.shape == mask.shape:
            mask = 0.68 * mask + 0.32 * self._prev_mask
        self._prev_mask = mask

        coverage = float(np.mean(mask > 0.45))
        return mask, coverage

    def close(self) -> None:
        self._segmenter.close()


class _NormPt:
    __slots__ = ("x", "y")

    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y


def _remap_x(lms, x0: float, x1: float) -> list[_NormPt]:
    span = x1 - x0
    return [_NormPt(x0 + p.x * span, p.y) for p in lms]


class HandSeal:
    """Detects the Naruto/Itachi Ram hand seal: both index fingers extended upright & touching, other fingers interlocked/curled."""

    def __init__(
        self,
        model_path: Path | None = None,
        hold_seconds: float = 0.10,
        cooldown_seconds: float = 2.2,
    ) -> None:
        path = model_path or (MODELS_DIR / "hand_landmarker.task")
        if not path.exists():
            raise FileNotFoundError(f"Missing hand landmarker model: {path}")
        # IMAGE mode avoids VIDEO temporal NMS merging the two interlocked hands into one.
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.22,
            min_hand_presence_confidence=0.22,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._hold_seconds = hold_seconds
        self._cooldown_seconds = cooldown_seconds
        self._hold_start: float | None = None
        self._last_trigger_time: float = -100.0
        self._require_release: bool = False

    @staticmethod
    def _dist(a, b) -> float:
        return math.hypot(a.x - b.x, a.y - b.y)

    @classmethod
    def _single_upright_candidate(cls, h) -> bool:
        s = max(cls._dist(h[0], h[9]), 0.04)
        idx_ext = (h[5].y - h[8].y) / s
        mid_below = (h[12].y - h[8].y) / s
        return idx_ext > 0.36 and mid_below > 0.12 and 0.08 <= h[9].x <= 0.92 and 0.14 <= h[9].y <= 0.99

    @classmethod
    def is_ram_seal(cls, h0, h1) -> tuple[bool, tuple[float, float]]:
        s0 = max(cls._dist(h0[0], h0[9]), 0.04)
        s1 = max(cls._dist(h1[0], h1[9]), 0.04)
        scale = 0.5 * (s0 + s1)

        wrist_dist = cls._dist(h0[0], h1[0])
        palm_dist = cls._dist(h0[9], h1[9])
        idx_tip_dist = cls._dist(h0[8], h1[8])
        idx_pip_dist = cls._dist(h0[6], h1[6])

        # Both index fingers upright, or one upright while the second hand's occluded index touches at the PIP
        idx_ext_0 = (h0[5].y - h0[8].y) / scale
        idx_ext_1 = (h1[5].y - h1[8].y) / scale
        up0 = idx_ext_0 > 0.38 and h0[8].y < h0[6].y
        up1 = idx_ext_1 > 0.38 and h1[8].y < h1[6].y
        both_up = up0 and up1
        one_up_occluded = (
            (up0 or up1)
            and min(idx_tip_dist, idx_pip_dist) < 0.42 * scale
            and min((h0[5].y - h0[6].y) / scale, (h1[5].y - h1[6].y) / scale) > 0.10
        )

        # Middle, ring, and pinky interlocked/curled lower than index tips (rejects flat prayer/open palms)
        mid_below_0 = (h0[12].y - h0[8].y) / scale
        mid_below_1 = (h1[12].y - h1[8].y) / scale
        ring_ext_0 = (h0[13].y - h0[16].y) / scale
        ring_ext_1 = (h1[13].y - h1[16].y) / scale
        pinky_ext_0 = (h0[17].y - h0[20].y) / scale
        pinky_ext_1 = (h1[17].y - h1[20].y) / scale
        others_tucked = (
            mid_below_0 > 0.14
            and mid_below_1 > 0.14
            and max(ring_ext_0, ring_ext_1) < 0.68
            and max(pinky_ext_0, pinky_ext_1) < 0.68
        )

        cx = 0.5 * (h0[9].x + h1[9].x)
        cy = 0.5 * (h0[9].y + h1[9].y)
        in_chest_zone = 0.08 <= cx <= 0.92 and 0.14 <= cy <= 0.99

        ok = (
            (both_up or one_up_occluded)
            and others_tucked
            and in_chest_zone
            and min(idx_tip_dist, idx_pip_dist) < 0.78 * scale
            and idx_pip_dist < 0.85 * scale
            and palm_dist < 1.35 * scale
            and 0.12 * scale <= wrist_dist < 2.25 * scale
        )
        return ok, (cx, cy)

    def _detect_lands(self, rgb_img: np.ndarray):
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_img))
        return self._landmarker.detect(mp_img).hand_landmarks

    def _try_split_center_crop(self, rgb_img: np.ndarray, orig_h: int, pad_h: int = 0) -> tuple[bool, tuple[float, float]]:
        """Split frame into overlapping left/right crops so MediaPipe detects each clasped hand independently."""
        ph, pw = rgb_img.shape[:2]
        cut_l = int(round(pw * 0.56))
        cut_r = int(round(pw * 0.44))
        rl = self._detect_lands(rgb_img[:, :cut_l])
        if not rl:
            return False, (0.5, 0.65)
        rr = self._detect_lands(rgb_img[:, cut_r:])
        if not rr:
            return False, (0.5, 0.65)
        h0 = _remap_x(rl[0], 0.0, cut_l / pw)
        h1 = _remap_x(rr[0], cut_r / pw, 1.0)
        s = 0.5 * (max(self._dist(h0[0], h0[9]), 0.04) + max(self._dist(h1[0], h1[9]), 0.04))
        if (h1[0].x - h0[0].x) < 0.14 * s and (h1[9].x - h0[9].x) < 0.03:
            return False, (0.5, 0.65)
        ok, center = self.is_ram_seal(h0, h1)
        if not ok:
            return False, (0.5, 0.65)
        return True, (center[0], min(1.0, center[1] * (orig_h + pad_h) / max(orig_h, 1)))

    def _try_split_joined_hands(self, padded_rgb: np.ndarray, lm, orig_h: int, pad_h: int) -> tuple[bool, tuple[float, float]]:
        """When MediaPipe NMS merges two joined hands into one, split around the index tip to verify both hands."""
        ph, pw = padded_rgb.shape[:2]
        mid_x = int(lm[8].x * pw)
        overlap = max(18, int(pw * 0.044))

        left_only = padded_rgb.copy()
        left_only[:, min(pw, mid_x + overlap):] = 0
        right_only = padded_rgb.copy()
        right_only[:, :max(0, mid_x - overlap)] = 0

        ll = self._detect_lands(left_only)
        lr = self._detect_lands(right_only)
        if len(ll) != 1 or len(lr) != 1:
            return False, (0.5, 0.65)

        h0, h1 = ll[0], lr[0]
        s = 0.5 * (max(self._dist(h0[0], h0[9]), 0.04) + max(self._dist(h1[0], h1[9]), 0.04))
        # Ensure the two halves actually found distinct left/right hands, not the same single palm twice
        if (h1[0].x - h0[0].x) < 0.14 * s and (h1[9].x - h0[9].x) < 0.03:
            return False, (0.5, 0.65)

        ok, center = self.is_ram_seal(h0, h1)
        if not ok:
            return False, (0.5, 0.65)
        return True, (center[0], min(1.0, center[1] * (orig_h + pad_h) / max(orig_h, 1)))

    def detect(self, rgb_small: np.ndarray, ts_ms: int = 0, now: float | None = None) -> HandSealState:
        now = time.perf_counter() if now is None else now

        lands = self._detect_lands(rgb_small)

        forming = False
        center = (0.5, 0.65)

        if len(lands) == 2:
            forming, center = self.is_ram_seal(lands[0], lands[1])

        if not forming:
            # Flip fallback catches asymmetric thumb/hand overlap
            lands_f = self._detect_lands(cv2.flip(rgb_small, 1))
            if len(lands_f) == 2:
                forming, center = self.is_ram_seal(lands_f[0], lands_f[1])
                center = (1.0 - center[0], center[1])

        # Bottom-padded + split-hand fallback for palm-only framing and NMS-merged joined hands
        if not forming:
            h, w = rgb_small.shape[:2]
            pad_h = max(32, int(h * 0.22))
            padded = cv2.copyMakeBorder(rgb_small, 0, pad_h, 0, 0, cv2.BORDER_REPLICATE)
            lands_p = self._detect_lands(padded)
            if len(lands_p) == 2:
                forming, center = self.is_ram_seal(lands_p[0], lands_p[1])
                center = (center[0], min(1.0, center[1] * (h + pad_h) / max(h, 1)))
            elif len(lands_p) == 1 and self._single_upright_candidate(lands_p[0]):
                lands_pf = self._detect_lands(cv2.flip(padded, 1))
                if len(lands_pf) == 2:
                    forming, center = self.is_ram_seal(lands_pf[0], lands_pf[1])
                    center = (1.0 - center[0], min(1.0, center[1] * (h + pad_h) / max(h, 1)))
                else:
                    forming, center = self._try_split_joined_hands(padded, lands_p[0], h, pad_h)
            if not forming:
                # Center-crop left/right split when low-contrast hoodie/framing hides both hands in full frame
                forming, center = self._try_split_center_crop(rgb_small, h, 0)
                if not forming:
                    forming, center = self._try_split_center_crop(padded, h, pad_h)

        if not forming:
            self._hold_start = None
            self._require_release = False
            return HandSealState(forming=False, triggered=False, progress=0.0, center=center)

        if self._require_release:
            return HandSealState(forming=True, triggered=False, progress=1.0, center=center)

        if self._hold_start is None:
            self._hold_start = now

        elapsed = now - self._hold_start
        progress = min(1.0, elapsed / max(self._hold_seconds, 1e-3))

        if elapsed >= self._hold_seconds and (now - self._last_trigger_time) >= self._cooldown_seconds:
            self._last_trigger_time = now
            self._require_release = True
            return HandSealState(forming=True, triggered=True, progress=1.0, center=center)

        return HandSealState(forming=True, triggered=False, progress=progress, center=center)

    def close(self) -> None:
        self._landmarker.close()


class AsyncHandSeal:
    """Runs HandSeal detection on a background thread so the 30fps GPU loop never stalls."""

    def __init__(self, **kwargs) -> None:
        self._detector = HandSeal(**kwargs)
        self._lock = threading.Lock()
        self._pending_frame: np.ndarray | None = None
        self._latest_state = HandSealState()
        self._pending_trigger = False
        self._event = threading.Event()
        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while self._running:
            self._event.wait(timeout=0.05)
            self._event.clear()
            if not self._running:
                break
            with self._lock:
                frame = self._pending_frame
                self._pending_frame = None
            if frame is None:
                continue
            st = self._detector.detect(frame)
            with self._lock:
                if st.triggered:
                    self._pending_trigger = True
                self._latest_state = st

    def submit_and_read(self, rgb_small: np.ndarray) -> HandSealState:
        with self._lock:
            self._pending_frame = rgb_small
            st = self._latest_state
            trig = self._pending_trigger
            self._pending_trigger = False
        self._event.set()
        return HandSealState(forming=st.forming, triggered=trig, progress=st.progress, center=st.center)

    def close(self) -> None:
        self._running = False
        self._event.set()
        self._thread.join(timeout=1.0)
        self._detector.close()


class EyeTracker:
    """Tracks iris centers and eyelid bounds for Sharingan shader overlay."""

    def __init__(self, model_path: Path | None = None) -> None:
        path = model_path or (MODELS_DIR / "face_landmarker.task")
        if not path.exists():
            raise FileNotFoundError(f"Missing face landmarker model: {path}")
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1
        self._prev_eyes: tuple[EyeInfo, EyeInfo] = (EyeInfo(), EyeInfo())

    @staticmethod
    def _extract_eye(lms, iris_center_idx: int, iris_ring: tuple[int, ...], top_idx: int, bot_idx: int, l_idx: int, r_idx: int) -> EyeInfo:
        c = lms[iris_center_idx]
        radii = [math.hypot(lms[i].x - c.x, lms[i].y - c.y) for i in iris_ring]
        radius = float(np.mean(radii))
        top_y = min(lms[top_idx].y, lms[bot_idx].y)
        bot_y = max(lms[top_idx].y, lms[bot_idx].y)
        left_x = min(lms[l_idx].x, lms[r_idx].x)
        right_x = max(lms[l_idx].x, lms[r_idx].x)
        # Require reasonable openness so blinked eyes don't glow through eyelids.
        if (bot_y - top_y) < radius * 0.45:
            return EyeInfo(valid=False)
        return EyeInfo(
            valid=True,
            cx=float(c.x),
            cy=float(c.y),
            radius=max(radius * 1.08, 0.004),
            top_y=float(top_y),
            bottom_y=float(bot_y),
            left_x=float(left_x),
            right_x=float(right_x),
        )

    @staticmethod
    def _smooth_eye(prev: EyeInfo, curr: EyeInfo, alpha: float = 0.72) -> EyeInfo:
        if not curr.valid:
            return EyeInfo(valid=False)
        if not prev.valid:
            return curr
        inv = 1.0 - alpha
        return EyeInfo(
            valid=True,
            cx=alpha * curr.cx + inv * prev.cx,
            cy=alpha * curr.cy + inv * prev.cy,
            radius=alpha * curr.radius + inv * prev.radius,
            top_y=alpha * curr.top_y + inv * prev.top_y,
            bottom_y=alpha * curr.bottom_y + inv * prev.bottom_y,
            left_x=alpha * curr.left_x + inv * prev.left_x,
            right_x=alpha * curr.right_x + inv * prev.right_x,
        )

    def track(self, rgb_small: np.ndarray, ts_ms: int) -> tuple[EyeInfo, EyeInfo]:
        ts_ms = max(ts_ms, self._last_ts + 1)
        self._last_ts = ts_ms

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_small))
        res = self._landmarker.detect_for_video(mp_img, ts_ms)

        if not res.face_landmarks:
            self._prev_eyes = (EyeInfo(), EyeInfo())
            return self._prev_eyes

        lms = res.face_landmarks[0]
        if len(lms) < 478:
            self._prev_eyes = (EyeInfo(), EyeInfo())
            return self._prev_eyes

        left = self._extract_eye(lms, 468, (469, 470, 471, 472), 159, 145, 33, 133)
        right = self._extract_eye(lms, 473, (474, 475, 476, 477), 386, 374, 362, 263)
        smoothed = (
            self._smooth_eye(self._prev_eyes[0], left),
            self._smooth_eye(self._prev_eyes[1], right),
        )
        self._prev_eyes = smoothed
        return smoothed

    def close(self) -> None:
        self._landmarker.close()
