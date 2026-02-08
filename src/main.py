#!/usr/bin/env python3
"""NaviGuide - Real-time object detection assistant for blind users.

Runs on NVIDIA Jetson Orin Nano with YOLO26n/YOLO11n + TensorRT.
Captures camera frames, detects objects, and announces them via TTS
with spatial audio cues (direction + distance).
"""

import argparse
import logging
from pathlib import Path
import signal
import sys
import time

import cv2
import yaml

from camera import Camera
from detector import Detector
from object_prioritizer import ObjectPrioritizer
from audio_feedback import AudioFeedback

# Project root is one level up from src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger("naviguide")


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="NaviGuide - Blind Assistance System")
    parser.add_argument(
        "--config", default=str(PROJECT_ROOT / "config" / "config.yaml"),
        help="Path to config file",
    )
    parser.add_argument(
        "--display", action="store_true", help="Show detection overlay window"
    )
    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config)
    cam_cfg = cfg["camera"]
    det_cfg = cfg["detector"]
    audio_cfg = cfg["audio"]
    prio_cfg = cfg["prioritizer"]

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    # Graceful shutdown
    running = True

    def signal_handler(sig, frame):
        nonlocal running
        logger.info("Shutting down...")
        running = False

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Initialize components
    camera = Camera(
        source=cam_cfg["source"],
        width=cam_cfg["width"],
        height=cam_cfg["height"],
        framerate=cam_cfg["framerate"],
        use_csi=cam_cfg["use_csi"],
    )

    # Resolve model path relative to project root if not absolute
    model_path = Path(det_cfg["model_path"])
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    detector = Detector(
        model_path=str(model_path),
        confidence_threshold=det_cfg["confidence_threshold"],
        iou_threshold=det_cfg["iou_threshold"],
        img_size=det_cfg["img_size"],
    )

    prioritizer = ObjectPrioritizer(
        cooldown_seconds=prio_cfg["cooldown_seconds"],
        max_announcements=prio_cfg["max_announcements"],
        close_cooldown_seconds=prio_cfg["close_cooldown_seconds"],
    )

    audio = AudioFeedback(
        speech_rate=audio_cfg["speech_rate"],
        volume=audio_cfg["volume"],
        voice=audio_cfg["voice"],
    )

    # Startup
    logger.info("Starting NaviGuide...")
    detector.load()
    audio.start()

    fps_counter = 0
    fps_time = time.time()

    with camera:
        logger.info("NaviGuide running. Press Ctrl+C to stop.")
        audio.announce("NaviGuide started. System ready.")

        while running:
            ret, frame = camera.read()
            if not ret:
                time.sleep(0.01)
                continue

            # Detect objects
            detections = detector.detect(frame)

            # Prioritize and filter
            frame_h, frame_w = frame.shape[:2]
            announcements = prioritizer.prioritize(detections, frame_w, frame_h)

            # Log detections and announce
            if detections:
                det_summary = ", ".join(
                    f"{d.class_name}({d.confidence:.0%})" for d in detections
                )
                logger.debug("Detected: %s", det_summary)

            for item in announcements:
                det = item["detection"]
                logger.info(
                    "[DETECT] %s conf=%.0f%% dir=%s dist=%s priority=%.2f",
                    det.class_name, det.confidence * 100,
                    item["direction"], item["distance"], item["priority_score"],
                )
                audio.announce_detection(item)

            # Optional display overlay
            if args.display:
                for det in detections:
                    x1, y1, x2, y2 = [int(v) for v in det.bbox]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"{det.class_name} {det.confidence:.1%}"
                    cv2.putText(
                        frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2,
                    )
                cv2.imshow("NaviGuide", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            # FPS logging
            fps_counter += 1
            elapsed = time.time() - fps_time
            if elapsed >= 5.0:
                fps = fps_counter / elapsed
                logger.info("FPS: %.1f | Detections: %d", fps, len(detections))
                fps_counter = 0
                fps_time = time.time()

    # Cleanup
    audio.announce("NaviGuide shutting down.")
    time.sleep(1)
    audio.stop()
    if args.display:
        cv2.destroyAllWindows()
    logger.info("NaviGuide stopped.")


if __name__ == "__main__":
    main()
