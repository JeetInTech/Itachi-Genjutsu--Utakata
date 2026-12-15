"""CLI entrypoint for CrowVanishCam (Itachi Karasu Bunshin virtual webcam)."""

from __future__ import annotations

import argparse

from src.app import AppConfig, run_app, run_self_test
from src.renderer import QUALITY_PRESETS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Itachi Crow Vanish Virtual Webcam (Karasu Bunshin)")
    p.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    p.add_argument("--width", type=int, default=1280, help="Output width (default: 1280)")
    p.add_argument("--height", type=int, default=720, help="Output height (default: 720)")
    p.add_argument("--fps", type=int, default=30, help="Target FPS (default: 30)")
    p.add_argument("--quality", choices=list(QUALITY_PRESETS.keys()), default="high", help="GPU quality preset")
    p.add_argument("--bg-delay", type=float, default=2.5, help="Initial background capture countdown seconds")
    p.add_argument("--no-vcam", action="store_true", help="Disable OBS Virtual Camera output")
    p.add_argument("--no-sound", action="store_true", help="Disable sound effects")
    p.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirror flip")
    p.add_argument("--headless", action="store_true", help="Disable local OpenCV preview window")
    p.add_argument("--windowed", action="store_true", help="Start preview in windowed mode instead of fullscreen")
    p.add_argument("--self-test", action="store_true", help="Run headless GPU/MediaPipe verification and exit")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test(args.quality)
    cfg = AppConfig(
        camera=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        quality=args.quality,
        use_vcam=not args.no_vcam,
        use_sound=not args.no_sound,
        mirror=not args.no_mirror,
        bg_delay=args.bg_delay,
        preview=not args.headless,
        fullscreen=not args.windowed,
    )
    return run_app(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
