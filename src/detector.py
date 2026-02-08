import logging
from pathlib import Path

import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)


def _get_device():
    """Auto-detect the best available device."""
    if torch.cuda.is_available():
        logger.info("CUDA available: %s", torch.cuda.get_device_name(0))
        return 0
    logger.warning("CUDA not available -- falling back to CPU (install Jetson PyTorch wheel!)")
    return "cpu"


class Detection:
    """A single detected object."""

    __slots__ = ("class_id", "class_name", "confidence", "bbox")

    def __init__(self, class_id, class_name, confidence, bbox):
        self.class_id = class_id
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox  # (x1, y1, x2, y2) in pixels

    @property
    def center_x(self):
        return (self.bbox[0] + self.bbox[2]) / 2

    @property
    def center_y(self):
        return (self.bbox[1] + self.bbox[3]) / 2

    @property
    def width(self):
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self):
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self):
        return self.width * self.height

    def __repr__(self):
        return (
            f"Detection({self.class_name}, conf={self.confidence:.2f}, "
            f"bbox=[{self.bbox[0]:.0f},{self.bbox[1]:.0f},"
            f"{self.bbox[2]:.0f},{self.bbox[3]:.0f}])"
        )


class Detector:
    """YOLO-based object detector optimized for Jetson Orin Nano.

    Supports loading a .pt model (auto-exports to TensorRT) or a
    pre-exported .engine file for fastest startup.
    """

    def __init__(self, model_path, confidence_threshold=0.4, iou_threshold=0.45,
                 img_size=640, device=None):
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size
        self.device = device if device is not None else _get_device()
        self.model = None

    def load(self):
        """Load the YOLO model. Accepts .pt, .onnx, or .engine files."""
        logger.info("Loading model from %s", self.model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        self.model = YOLO(str(self.model_path))

        # If it's a .pt file, export to TensorRT engine for optimal Jetson perf
        if self.model_path.suffix == ".pt":
            logger.info("Exporting to TensorRT INT8 engine (first run only)...")
            self.model.export(
                format="engine",
                half=True,  # FP16 (use int8=True if calibration data available)
                imgsz=self.img_size,
                device=self.device,
            )
            engine_path = self.model_path.with_suffix(".engine")
            logger.info("Loading TensorRT engine: %s", engine_path)
            self.model = YOLO(str(engine_path))

        logger.info("Model loaded successfully")
        return self

    def detect(self, frame):
        """Run detection on a single frame.

        Args:
            frame: BGR numpy array from camera.

        Returns:
            List of Detection objects.
        """
        results = self.model.predict(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            device=self.device,
            verbose=False,
        )

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                cls_name = result.names[cls_id]

                detections.append(Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                ))

        return detections
