# CrowVanishCam (Karasu Bunshin)

Virtual webcam effect inspired by Itachi Uchiha's **Karasu Bunshin / Tsukuyomi**: join your hands in front of your chest (or press `V`) to trigger glowing Sharingan eyes, a crimson Tsukuyomi flash, and dissolve into a motion-blurred 3D flock of crows—leaving only your empty room on **OBS Virtual Camera** for Zoom, Microsoft Teams, Google Meet, or Discord.

## Quick Start

```powershell
.\run.bat
```

Or directly via the virtual environment:

```powershell
.venv\Scripts\python.exe main.py
```

### Using in Zoom / Microsoft Teams / Google Meet
1. Start `CrowVanishCam` (`.\run.bat`).
2. Step out of frame during the initial 2.5s countdown (or press `C` to capture immediately, or `B` anytime to recapture the clean room background).
3. In Zoom / Teams / Meet, select **`OBS Virtual Camera`** as your camera.
4. Hold both hands together in front of your chest (or press `V`) to vanish into crows—and do it again to materialize back!

> **Note:** The status HUD is shown only in the local `CrowVanishCam` preview window; the `OBS Virtual Camera` feed sent to your meeting is completely clean.

## Controls

| Key | Action |
|---|---|
| Hands together at chest / `V` | Toggle vanish / reappear |
| `B` | Recapture clean room background (2.5s countdown) |
| `C` | Capture background immediately during countdown |
| `E` | Toggle always-on Sharingan eyes (`AUTO` vs `ON`) |
| `M` | Toggle horizontal mirror |
| `S` | Mute / unmute sound effects |
| `F` | Toggle fullscreen / windowed preview |
| `Q` / `Esc` | Quit |

## CLI Options

- `--camera 0`: Webcam index
- `--quality {low,medium,high}`: GPU crow/motion-blur preset (default: `high`)
- `--bg-delay 2.5`: Initial background capture countdown in seconds
- `--no-vcam`: Preview window only (skip OBS Virtual Camera)
- `--no-sound`: Disable sound effects
- `--no-mirror`: Disable horizontal flip
- `--windowed`: Start preview in windowed mode instead of fullscreen
- `--self-test`: Run headless GPU + MediaPipe verification
