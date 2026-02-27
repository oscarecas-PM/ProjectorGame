import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="Interactive Projection Game")
    parser.add_argument("--mode", choices=["dev", "projector"], default="dev",
                        help="Run mode: dev (windowed, mouse+camera) or projector (fullscreen)")
    parser.add_argument("--calibrate", action="store_true",
                        help="Run camera-projector calibration")
    parser.add_argument("--camera-index", type=int, default=None,
                        help="Camera device index (default: 0)")
    args = parser.parse_args()

    if args.calibrate:
        from calibration import run_calibration
        success = run_calibration(camera_index=args.camera_index)
        sys.exit(0 if success else 1)
    else:
        from app import run
        run(mode=args.mode, camera_index=args.camera_index)


if __name__ == "__main__":
    main()
