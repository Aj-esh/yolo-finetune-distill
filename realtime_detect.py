from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Realtime YOLO detection from a webcam using OpenCV.")
    p.add_argument(
        "--weights",
        "-w",
        required=True,
        help="Path to YOLO weights (.pt/.onnx/...).",
    )
    p.add_argument(
        "--camera",
        "-c",
        type=int,
        default=0,
        help="Webcam index (default: 0).",
    )
    p.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size (default: 640).",
    )
    p.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25).",
    )
    p.add_argument(
        "--device",
        default=None,
        help="Device for inference: 'cpu', '0', '0,1', etc. (default: auto).",
    )
    p.add_argument(
        "--show-fps",
        action="store_true",
        help="Overlay FPS on the preview.",
    )
    p.add_argument(
        "--half",
        action="store_true",
        help="Use FP16 (GPU only).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"ERROR: weights not found: {weights_path}", file=sys.stderr)
        return 2

    try:
        from ultralytics import YOLO
    except Exception as e:
        print(
            "ERROR: ultralytics is not installed or failed to import.\n"
            "Install with: pip install ultralytics\n"
            f"Details: {e}",
            file=sys.stderr,
        )
        return 2

    print(f"Loading model: {weights_path}")
    model = YOLO(str(weights_path))

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"ERROR: cannot open camera index {args.camera}", file=sys.stderr)
        return 2

    # Warmup (helps stabilize first inference latency)
    _ = model.predict(
        source=[0] * (args.imgsz * args.imgsz * 3),
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        half=args.half,
        verbose=False,
    )

    prev_t = time.perf_counter()
    fps = 0.0

    print("Starting realtime detection. Press 'q' or 'Esc' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("WARNING: failed to read frame", file=sys.stderr)
            break

        # Ultralytics expects BGR numpy arrays (OpenCV frames are BGR) -> ok.
        results = model.predict(
            source=frame,
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
            half=args.half,
            verbose=False,
        )

        annotated = results[0].plot()  # BGR image with boxes

        if args.show_fps:
            now = time.perf_counter()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else (1.0 / dt)
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow("YOLO Realtime", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
