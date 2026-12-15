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


class HandSeal:
    """Detects the Naruto/Itachi Ram hand seal: both index fingers extended upright & touching, other fingers interlocked/curled."""

    def __init__(
        self,
        model_path: Path | None = None,
        hold_seconds: float = 0.14,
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
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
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
        return idx_ext > 0.50 and mid_below > 0.18 and 0.16 <= h[9].x <= 0.84 and 0.18 <= h[9].y <= 0.94

    @classmethod
    def is_ram_seal(cls, h0, h1) -> tuple[bool, tuple[float, float]]:
        s0 = max(cls._dist(h0[0], h0[9]), 0.04)
        s1 = max(cls._dist(h1[0], h1[9]), 0.04)
        scale = 0.5 * (s0 + s1)

        wrist_dist = cls._dist(h0[0], h1[0])
        palm_dist = cls._dist(h0[9], h1[9])
        idx_tip_dist = cls._dist(h0[8], h1[8])
        idx_pip_dist = cls._dist(h0[6], h1[6])

        # Both index fingers extended straight upward (tip clearly above PIP and MCP)
        idx_ext_0 = (h0[5].y - h0[8].y) / scale
        idx_ext_1 = (h1[5].y - h1[8].y) / scale
        index_upright = (
            idx_ext_0 > 0.52
            and idx_ext_1 > 0.52
            and h0[8].y < h0[6].y
            and h1[8].y < h1[6].y
        )

        # Middle, ring, and pinky interlocked/curled lower than index tips (rejects flat prayer/open palms)
        mid_below_0 = (h0[12].y - h0[8].y) / scale
        mid_below_1 = (h1[12].y - h1[8].y) / scale
        ring_ext_0 = (h0[13].y - h0[16].y) / scale
        ring_ext_1 = (h1[13].y - h1[16].y) / scale
        pinky_ext_0 = (h0[17].y - h0[20].y) / scale
        pinky_ext_1 = (h1[17].y - h1[20].y) / scale
        others_tucked = (
            mid_below_0 > 0.22
            and mid_below_1 > 0.22
            and max(ring_ext_0, ring_ext_1) < 0.58
            and max(pinky_ext_0, pinky_ext_1) < 0.58
        )

        cx = 0.5 * (h0[9].x + h1[9].x)
        cy = 0.5 * (h0[9].y + h1[9].y)
        in_chest_zone = 0.14 <= cx <= 0.86 and 0.18 <= cy <= 0.96

        ok = (
            index_upright
            and others_tucked
            and in_chest_zone
            and idx_tip_dist < 0.52 * scale
            and idx_pip_dist < 0.65 * scale
            and palm_dist < 1.15 * scale
            and wrist_dist < 1.85 * scale
        )
        return ok, (cx, cy)

    def detect(self, rgb_small: np.ndarray, ts_ms: int = 0, now: float | None = None) -> HandSealState:
        now = time.perf_counter() if now is None else now

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_small))
        res = self._landmarker.detect(mp_img)

        forming = False
        center = (0.5, 0.65)

        if len(res.hand_landmarks) == 2:
            forming, center = self.is_ram_seal(res.hand_landmarks[0], res.hand_landmarks[1])
        elif len(res.hand_landmarks) == 1 and self._single_upright_candidate(res.hand_landmarks[0]):
            # Fallback flip helps when one overlapped thumb/hand asymmetrically hides the second palm
            flipped = cv2.flip(rgb_small, 1)
            res_f = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(flipped)))
            if len(res_f.hand_landmarks) == 2:
                forming, center = self.is_ram_seal(res_f.hand_landmarks[0], res_f.hand_landmarks[1])
                center = (1.0 - center[0], center[1])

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
