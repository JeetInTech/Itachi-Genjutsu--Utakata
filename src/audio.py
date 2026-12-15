"""Procedural crow, wing-flap, and Sharingan/Tsukuyomi sound effect generator and async player."""

from __future__ import annotations

import threading
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter, sosfilt
import sounddevice as sd


SFX_DIR = Path(__file__).resolve().parent.parent / "assets" / "sfx"
SR = 44100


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
    """Synthesize a single raspy crow 'kraa' vocalization via formant-filtered glottal train."""
    n = int(dur * SR)
    t = np.linspace(0.0, dur, n, endpoint=False)

    # Slight pitch rise then downward drop + vocal fry jitter
    f0 = pitch_hz * (1.0 + 0.14 * np.sin(np.pi * t / dur) - 0.22 * (t / dur))
    f0 += rng.normal(0.0, 4.5, n)
    phase = np.cumsum(2.0 * np.pi * np.maximum(f0, 60.0) / SR)

    # Harsh glottal pulse + throat rasp noise
    glottal = np.tanh(3.2 * np.sin(phase)) + 0.55 * np.sin(2.0 * phase) + 0.35 * np.sin(3.0 * phase)
    rasp = rng.normal(0.0, 0.45, n) * (0.5 + 0.5 * np.sin(phase))
    src = glottal + rasp

    # Three crow vocal tract formants
    f1 = _bandpass(src, 620.0, 980.0) * 1.15
    f2 = _bandpass(src, 1300.0, 1950.0) * 1.00
    f3 = _bandpass(src, 2350.0, 3200.0) * 0.55
    caw = f1 + f2 + f3

    # Envelope: crisp attack, bumpy sustain, rapid decay
    att = int(0.028 * SR)
    dec = int(0.085 * SR)
    env = np.ones(n, dtype=np.float64)
    if att > 0:
        env[:att] = np.linspace(0.0, 1.0, att)
    if dec > 0 and dec < n:
        env[-dec:] = np.linspace(1.0, 0.0, dec) ** 1.4
    # Subtle amplitude rasp modulation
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

    # High metallic Sharingan ring + pitch bend
    freq = 2120.0 + 340.0 * np.exp(-t * 14.0)
    phase = np.cumsum(2.0 * np.pi * freq / SR)
    ring = (
        0.55 * np.sin(phase)
        + 0.25 * np.sin(phase * 1.503)
        + 0.15 * np.sin(phase * 2.41)
    ) * np.exp(-t * 5.8)

    # Deep genjutsu sub-bass drop
    sub_f = 95.0 * np.exp(-t * 3.8) + 38.0
    sub_phase = np.cumsum(2.0 * np.pi * sub_f / SR)
    sub = np.sin(sub_phase) * np.exp(-t * 4.5) * 0.75

    att = int(0.008 * SR)
    env = np.ones(n, dtype=np.float64)
    env[:att] = np.linspace(0.0, 1.0, att)
    sig = (ring * 0.55 + sub * 0.85) * env
    return np.stack([sig, sig], axis=1).astype(np.float32)


def _mix_pan(buf: np.ndarray, mono: np.ndarray, start_sec: float, gain: float, pan: float) -> None:
    """Mix mono clip into stereo buffer with constant-power pan in [-1, 1]."""
    idx = int(start_sec * SR)
    if idx >= len(buf):
        return
    end = min(len(buf), idx + len(mono))
    clip = mono[: end - idx]
    theta = (np.clip(pan, -1.0, 1.0) + 1.0) * (np.pi * 0.25)
    l_gain = float(np.cos(theta)) * gain
    r_gain = float(np.sin(theta)) * gain
    buf[idx:end, 0] += clip * l_gain
    buf[idx:end, 1] += clip * r_gain


def _write_wav(path: Path, stereo: np.ndarray) -> None:
    peak = float(np.max(np.abs(stereo))) + 1e-6
    norm = np.clip(stereo / max(peak, 1.0) * 0.88, -1.0, 1.0)
    pcm = (norm * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
        pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32767.0
        if ch == 1:
            pcm = np.stack([pcm, pcm], axis=1)
        else:
            pcm = pcm.reshape((-1, ch))[:, :2]
        return pcm


def ensure_sfx_assets(force: bool = False) -> dict[str, Path]:
    """Generate clean procedural SFX WAVs if missing (can be replaced by user with custom WAVs)."""
    SFX_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "sharingan": SFX_DIR / "sharingan.wav",
        "vanish": SFX_DIR / "vanish.wav",
        "reappear": SFX_DIR / "reappear.wav",
    }

    if force or not paths["sharingan"].exists():
        _write_wav(paths["sharingan"], _synth_sharingan_chime())

    if force or not paths["vanish"].exists():
        rng = np.random.default_rng(101)
        dur = 2.25
        buf = np.zeros((int(dur * SR), 2), dtype=np.float32)
        chime = _synth_sharingan_chime(0.75)
        buf[: len(chime)] += chime * 0.72

        # Bursting flock of crow caws fanning outward in stereo
        caw_specs = [
            (0.05, 0.33, 162.0, 0.75, -0.15),
            (0.14, 0.28, 138.0, 0.65, 0.35),
            (0.24, 0.36, 152.0, 0.58, -0.55),
            (0.36, 0.27, 174.0, 0.52, 0.62),
            (0.49, 0.31, 141.0, 0.44, -0.78),
            (0.66, 0.29, 158.0, 0.36, 0.80),
            (0.88, 0.25, 166.0, 0.24, -0.45),
        ]
        for st, cd, pitch, gain, pan in caw_specs:
            _mix_pan(buf, _synth_crow_caw(rng, cd, pitch), st, gain, pan)

        wings_l = _synth_wing_whoosh(rng, 1.9, flap_hz=11.0, fade_in=0.04, fade_out=1.15)
        wings_r = _synth_wing_whoosh(rng, 1.9, flap_hz=10.3, fade_in=0.06, fade_out=1.15)
        _mix_pan(buf, wings_l, 0.04, 0.55, -0.55)
        _mix_pan(buf, wings_r, 0.06, 0.55, 0.55)
        _write_wav(paths["vanish"], buf)

    if force or not paths["reappear"].exists():
        rng = np.random.default_rng(202)
        dur = 2.05
        buf = np.zeros((int(dur * SR), 2), dtype=np.float32)

        # Incoming swirling wings crescendo into materialization snap
        wings_l = _synth_wing_whoosh(rng, 1.35, flap_hz=11.5, fade_in=0.55, fade_out=0.28)
        wings_r = _synth_wing_whoosh(rng, 1.35, flap_hz=10.8, fade_in=0.55, fade_out=0.28)
        _mix_pan(buf, wings_l, 0.02, 0.52, -0.65)
        _mix_pan(buf, wings_r, 0.04, 0.52, 0.65)

        caw_specs = [
            (0.12, 0.28, 146.0, 0.34, -0.75),
            (0.30, 0.30, 164.0, 0.44, 0.70),
            (0.55, 0.32, 150.0, 0.58, -0.30),
            (0.76, 0.29, 170.0, 0.66, 0.22),
            (1.06, 0.24, 155.0, 0.35, 0.0),
        ]
        for st, cd, pitch, gain, pan in caw_specs:
            _mix_pan(buf, _synth_crow_caw(rng, cd, pitch), st, gain, pan)

        chime = _synth_sharingan_chime(0.65)
        idx = int(1.02 * SR)
        end = min(len(buf), idx + len(chime))
        buf[idx:end] += chime[: end - idx] * 0.72
        _write_wav(paths["reappear"], buf)

    return paths


class SoundEngine:
    """Non-blocking stereo SFX mixer using sounddevice."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._lock = threading.Lock()
        self._active: list[tuple[np.ndarray, int]] = []
        self._clips: dict[str, np.ndarray] = {}
        self._stream: sd.OutputStream | None = None

        paths = ensure_sfx_assets()
        for name, p in paths.items():
            try:
                self._clips[name] = _read_wav(p)
            except Exception:
                pass

        if self.enabled:
            try:
                self._stream = sd.OutputStream(
                    samplerate=SR,
                    channels=2,
                    dtype="float32",
                    blocksize=1024,
                    callback=self._audio_callback,
                )
                self._stream.start()
            except Exception:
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

    def play(self, name: str) -> None:
        if not self.enabled or self._stream is None:
            return
        clip = self._clips.get(name)
        if clip is None:
            return
        with self._lock:
            self._active.append((clip, 0))

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
