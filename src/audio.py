"""Sharingan, Mangekyo, and crow sound effects mixer (real downloaded SFX + procedural fallback)."""

from __future__ import annotations

import threading
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt
import sounddevice as sd


SFX_DIR = Path(__file__).resolve().parent.parent / "assets" / "sfx"
SR = 44100
VANISH_CROW_DELAY = 2.65


def _bandpass(x: np.ndarray, low_hz: float, high_hz: float, order: int = 3) -> np.ndarray:
    nyq = 0.5 * SR
    lo = max(20.0, low_hz) / nyq
    hi = min(nyq - 100.0, high_hz) / nyq
    sos = butter(order, [lo, hi], btype="band", output="sos")
    return sosfilt(sos, x)


def _lowpass(x: np.ndarray, cutoff_hz: float, order: int = 3) -> np.ndarray:
    nyq = 0.5 * SR
    sos = butter(order, min(cutoff_hz, nyq - 100.0) / nyq, btype="low", output="sos")
    return sosfilt(sos, x)


def _synth_crow_caw(rng: np.random.Generator, dur: float = 0.34, pitch_hz: float = 148.0) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0.0, dur, n, endpoint=False)
    f0 = pitch_hz * (1.0 + 0.14 * np.sin(np.pi * t / dur) - 0.22 * (t / dur)) + rng.normal(0.0, 4.5, n)
    phase = np.cumsum(2.0 * np.pi * np.maximum(f0, 60.0) / SR)
    glottal = np.tanh(3.2 * np.sin(phase)) + 0.55 * np.sin(2.0 * phase) + 0.35 * np.sin(3.0 * phase)
    rasp = rng.normal(0.0, 0.45, n) * (0.5 + 0.5 * np.sin(phase))
    src = glottal + rasp
    caw = _bandpass(src, 620.0, 980.0) * 1.15 + _bandpass(src, 1300.0, 1950.0) + _bandpass(src, 2350.0, 3200.0) * 0.55
    att, dec = int(0.028 * SR), int(0.085 * SR)
    env = np.ones(n, dtype=np.float64)
    if att > 0:
        env[:att] = np.linspace(0.0, 1.0, att)
    if dec > 0 and dec < n:
        env[-dec:] = np.linspace(1.0, 0.0, dec) ** 1.4
    env *= 0.85 + 0.15 * np.sin(2.0 * np.pi * 42.0 * t)
    return (caw * env).astype(np.float32)


def _synth_wing_whoosh(rng: np.random.Generator, dur: float, flap_hz: float, fade_in: float, fade_out: float) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0.0, dur, n, endpoint=False)
    noise = rng.normal(0.0, 1.0, n)
    rustle = _bandpass(noise, 220.0, 1900.0, order=2)
    thump = _lowpass(noise, 240.0, order=2) * 1.6
    pulse = (0.5 + 0.5 * np.sin(2.0 * np.pi * flap_hz * t)) ** 1.8
    env = np.ones(n, dtype=np.float64)
    if fade_in > 0:
        fi = min(n, int(fade_in * SR))
        env[:fi] = np.linspace(0.0, 1.0, fi) ** 1.2
    if fade_out > 0:
        fo = min(n, int(fade_out * SR))
        env[-fo:] *= np.linspace(1.0, 0.0, fo) ** 1.5
    return ((rustle * 0.85 + thump * 0.45) * pulse * env).astype(np.float32)


def _synth_sharingan_chime(dur: float = 0.72) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0.0, dur, n, endpoint=False)
    freq = 2120.0 + 340.0 * np.exp(-t * 14.0)
    phase = np.cumsum(2.0 * np.pi * freq / SR)
    ring = (0.55 * np.sin(phase) + 0.25 * np.sin(phase * 1.503) + 0.15 * np.sin(phase * 2.41)) * np.exp(-t * 5.8)
    sub_phase = np.cumsum(2.0 * np.pi * (95.0 * np.exp(-t * 3.8) + 38.0) / SR)
    sub = np.sin(sub_phase) * np.exp(-t * 4.5) * 0.75
    att = int(0.008 * SR)
    env = np.ones(n, dtype=np.float64)
    env[:att] = np.linspace(0.0, 1.0, att)
    sig = (ring * 0.55 + sub * 0.85) * env
    return np.stack([sig, sig], axis=1).astype(np.float32)


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
        pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32767.0
        if ch == 1:
            return np.stack([pcm, pcm], axis=1)
        return pcm.reshape((-1, ch))[:, :2]


def _write_wav(path: Path, stereo: np.ndarray) -> None:
    # Soft-clip + normalize cleanly so SFX are punchy and audible without digital harshness
    peak = float(np.max(np.abs(stereo))) + 1e-6
    scaled = stereo / max(peak, 1e-6) * 0.92
    pcm = (np.clip(scaled, -1.0, 1.0) * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def _trim_and_norm(stereo: np.ndarray, thresh: float = 0.03, max_dur: float | None = None) -> np.ndarray:
    env = np.max(np.abs(stereo), axis=1)
    peak = float(env.max()) + 1e-6
    idx = np.where(env > peak * thresh)[0]
    start = max(0, int(idx[0]) - int(0.015 * SR)) if len(idx) else 0
    clip = stereo[start:].copy()
    if max_dur is not None:
        clip = clip[: int(max_dur * SR)]
    clip_peak = float(np.max(np.abs(clip))) + 1e-6
    return (clip / clip_peak * 0.90).astype(np.float32)


def _mix_stereo(dst: np.ndarray, src: np.ndarray, start_sec: float, gain: float, fade_in: float = 0.01, fade_out: float = 0.08) -> None:
    idx = int(start_sec * SR)
    if idx >= len(dst):
        return
    end = min(len(dst), idx + len(src))
    chunk = src[: end - idx].copy()
    n = len(chunk)
    if fade_in > 0:
        fi = min(n, int(fade_in * SR))
        chunk[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    if fade_out > 0:
        fo = min(n, int(fade_out * SR))
        chunk[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]
    dst[idx:end] += chunk * gain


def _mix_pan(buf: np.ndarray, mono: np.ndarray, start_sec: float, gain: float, pan: float) -> None:
    idx = int(start_sec * SR)
    if idx >= len(buf):
        return
    end = min(len(buf), idx + len(mono))
    clip = mono[: end - idx]
    theta = (np.clip(pan, -1.0, 1.0) + 1.0) * (np.pi * 0.25)
    buf[idx:end, 0] += clip * (float(np.cos(theta)) * gain)
    buf[idx:end, 1] += clip * (float(np.sin(theta)) * gain)


def ensure_sfx_assets(force: bool = False) -> dict[str, Path]:
    """Prepare sharingan.wav, vanish.wav, reappear.wav (using downloaded anime/crow WAVs when present)."""
    SFX_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "sharingan": SFX_DIR / "sharingan.wav",
        "vanish": SFX_DIR / "vanish.wav",
        "reappear": SFX_DIR / "reappear.wav",
    }

    raw_shar = SFX_DIR / "sharingan_raw.wav"
    raw_mang = SFX_DIR / "mangekyo_raw.wav"
    raw_crows = SFX_DIR / "crows_raw.wav"
    has_real = raw_shar.exists() and raw_mang.exists() and raw_crows.exists()

    if has_real:
        shar_clip = _trim_and_norm(_read_wav(raw_shar), thresh=0.05, max_dur=1.45)
        mang_clip = _trim_and_norm(_read_wav(raw_mang), thresh=0.04, max_dur=None)
        # Boost the post-dialog Mangekyo "cheng" SFX (~1.76s+) so it lands with clear impact
        cheng_idx = min(len(mang_clip), int(1.76 * SR))
        if cheng_idx < len(mang_clip):
            ramp = min(len(mang_clip) - cheng_idx, int(0.06 * SR))
            gain_curve = np.full(len(mang_clip) - cheng_idx, 1.38, dtype=np.float32)
            gain_curve[:ramp] = np.linspace(1.0, 1.38, ramp, dtype=np.float32)
            mang_clip = mang_clip.copy()
            mang_clip[cheng_idx:] = np.tanh(mang_clip[cheng_idx:] * gain_curve[:, None]).astype(np.float32)

        crows_clip = _trim_and_norm(_read_wav(raw_crows), thresh=0.06, max_dur=2.60)
        # Boost crow caws slightly via soft saturation so they cut through clearly
        crows_clip = np.tanh(crows_clip * 2.2).astype(np.float32)

        if force or not paths["sharingan"].exists():
            _write_wav(paths["sharingan"], shar_clip)

        if force or not paths["vanish"].exists():
            rng = np.random.default_rng(101)
            dur = VANISH_CROW_DELAY + 2.40
            buf = np.zeros((int(dur * SR), 2), dtype=np.float32)
            # 1) Dialog ("Mangekyou Sharingan") plays first, 2) Sharingan "cheng" hits (~1.80s), 3) crows burst after
            _mix_stereo(buf, mang_clip, 0.0, gain=0.92, fade_in=0.005, fade_out=0.25)
            _mix_stereo(buf, crows_clip, VANISH_CROW_DELAY, gain=0.90, fade_in=0.04, fade_out=0.55)
            wings_l = _synth_wing_whoosh(rng, 1.7, flap_hz=9.5, fade_in=0.03, fade_out=0.95)
            wings_r = _synth_wing_whoosh(rng, 1.7, flap_hz=9.0, fade_in=0.05, fade_out=0.95)
            _mix_pan(buf, wings_l, max(0.0, VANISH_CROW_DELAY - 0.02), 0.36, -0.5)
            _mix_pan(buf, wings_r, VANISH_CROW_DELAY, 0.36, 0.5)
            _write_wav(paths["vanish"], np.tanh(buf * 1.15))

        if force or not paths["reappear"].exists():
            rng = np.random.default_rng(202)
            dur = 2.25
            buf = np.zeros((int(dur * SR), 2), dtype=np.float32)
            _mix_stereo(buf, crows_clip, 0.0, gain=0.85, fade_in=0.35, fade_out=0.50)
            wings_l = _synth_wing_whoosh(rng, 1.35, flap_hz=10.5, fade_in=0.45, fade_out=0.30)
            wings_r = _synth_wing_whoosh(rng, 1.35, flap_hz=9.8, fade_in=0.45, fade_out=0.30)
            _mix_pan(buf, wings_l, 0.02, 0.38, -0.6)
            _mix_pan(buf, wings_r, 0.04, 0.38, 0.6)
            # Hit Sharingan eye-activation SFX right as crows stick together & Sharingan ignites (~0.82s)
            _mix_stereo(buf, shar_clip, 0.78, gain=0.95, fade_in=0.005, fade_out=0.25)
            _write_wav(paths["reappear"], np.tanh(buf * 1.15))
        return paths

    # Procedural fallback
    if force or not paths["sharingan"].exists():
        _write_wav(paths["sharingan"], _synth_sharingan_chime())
    if force or not paths["vanish"].exists():
        rng = np.random.default_rng(101)
        buf = np.zeros((int((VANISH_CROW_DELAY + 2.25) * SR), 2), dtype=np.float32)
        chime = _synth_sharingan_chime(0.75)
        _mix_stereo(buf, chime, max(0.0, VANISH_CROW_DELAY - 0.85), gain=0.85)
        for st, cd, pitch, gain, pan in [
            (0.05, 0.33, 162.0, 0.90, -0.15),
            (0.16, 0.28, 138.0, 0.80, 0.35),
            (0.28, 0.36, 152.0, 0.72, -0.55),
            (0.42, 0.27, 174.0, 0.65, 0.62),
        ]:
            _mix_pan(buf, _synth_crow_caw(rng, cd, pitch), VANISH_CROW_DELAY + st, gain, pan)
        _write_wav(paths["vanish"], buf)
    if force or not paths["reappear"].exists():
        rng = np.random.default_rng(202)
        buf = np.zeros((int(2.05 * SR), 2), dtype=np.float32)
        for st, cd, pitch, gain, pan in [
            (0.12, 0.28, 146.0, 0.55, -0.75),
            (0.32, 0.30, 164.0, 0.68, 0.70),
            (0.58, 0.32, 150.0, 0.82, -0.30),
        ]:
            _mix_pan(buf, _synth_crow_caw(rng, cd, pitch), st, gain, pan)
        _mix_stereo(buf, _synth_sharingan_chime(0.65), 0.85, gain=0.90)
        _write_wav(paths["reappear"], buf)

    return paths


def _pick_output_device() -> int | None:
    """Prefer Windows Sound Mapper so audio follows active speakers/headphones/FxSound."""
    try:
        for idx, dev in enumerate(sd.query_devices()):
            if dev.get("max_output_channels", 0) >= 2 and "Microsoft Sound Mapper" in dev.get("name", ""):
                return idx
    except Exception:
        pass
    return None


class SoundEngine:
    """Non-blocking stereo SFX mixer using sounddevice."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._lock = threading.Lock()
        self._active: list[tuple[np.ndarray, int]] = []
        self._clips: dict[str, np.ndarray] = {}
        self._stream: sd.OutputStream | None = None
        self.device_name: str = "Disabled"

        paths = ensure_sfx_assets()
        for name, p in paths.items():
            try:
                self._clips[name] = _read_wav(p)
            except Exception:
                pass

        if self.enabled:
            dev_idx = _pick_output_device()
            try:
                self._stream = sd.OutputStream(
                    device=dev_idx,
                    samplerate=SR,
                    channels=2,
                    dtype="float32",
                    blocksize=1024,
                    callback=self._audio_callback,
                )
                self._stream.start()
                info = sd.query_devices(self._stream.device)
                self.device_name = str(info.get("name", "Default Output"))
            except Exception as exc:
                print(f"[Itachi] Audio disabled ({exc})")
                self._stream = None
                self.enabled = False

    def _audio_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        outdata.fill(0.0)
        if not self.enabled:
            return
        with self._lock:
            still_playing: list[tuple[np.ndarray, int]] = []
            for clip, pos in self._active:
                rem = len(clip) - pos
                if rem <= 0:
                    continue
                take = min(frames, rem)
                outdata[:take] += clip[pos : pos + take]
                if pos + take < len(clip):
                    still_playing.append((clip, pos + take))
            self._active = still_playing
        np.clip(outdata, -0.95, 0.95, out=outdata)

    def stop(self, name: str) -> None:
        clip = self._clips.get(name)
        if clip is None:
            return
        with self._lock:
            self._active = [(c, p) for c, p in self._active if c is not clip]

    def play(self, name: str) -> None:
        if not self.enabled or self._stream is None:
            return
        clip = self._clips.get(name)
        if clip is None:
            return
        with self._lock:
            # Avoid stacking identical long transition clips, and clear short Sharingan preview when vanish/reappear starts
            if name in ("vanish", "reappear"):
                shar = self._clips.get("sharingan")
                self._active = [(c, p) for c, p in self._active if c is not clip and c is not shar]
            else:
                self._active = [(c, p) for c, p in self._active if c is not clip]
            self._active.append((clip, 0))

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
