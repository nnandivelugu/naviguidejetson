#!/usr/bin/env python3
"""Export a YOLO model to TensorRT engine for Jetson Orin Nano.

Usage:
    python scripts/export_model.py --model yolo11n.pt --output models/yolo11n.engine
    python scripts/export_model.py --model yolo26n.pt --int8  # INT8 quantization
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Export YOLO to TensorRT engine")
    parser.add_argument(
        "--model", default="yolo11n.pt",
        help="Source model (.pt file, will be downloaded if not found)",
    )
    parser.add_argument(
        "--output", default="models/yolo11n.engine",
        help="Output path for the TensorRT engine",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument(
        "--int8", action="store_true",
        help="Use INT8 quantization (requires calibration, higher speed)",
    )
    parser.add_argument(
        "--fp16", action="store_true", default=True,
        help="Use FP16 precision (default, good balance)",
    )
    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    model = YOLO(args.model)

    print(f"Exporting to TensorRT (imgsz={args.imgsz}, int8={args.int8}, fp16={args.fp16})")
    export_path = model.export(
        format="engine",
        imgsz=args.imgsz,
        half=args.fp16,
        int8=args.int8,
    )

    # Move to target location
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if str(export_path) != str(output_path):
        shutil.move(str(export_path), str(output_path))

    print(f"Engine saved to: {output_path}")
    print(f"Engine size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
