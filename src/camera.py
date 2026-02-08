import logging
import time
from pathlib import Path

import cv2

logger = logging.getLogger(__name__)


def gstreamer_pipeline(
    sensor_id=0,
    capture_width=1280,
    capture_height=720,
    display_width=640,
    display_height=480,
    framerate=30,
    flip_method=0,
):
    """Build a GStreamer pipeline string for CSI camera on Jetson."""
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=(int){capture_width}, "
        f"height=(int){capture_height}, framerate=(fraction){framerate}/1 ! "
        f"nvvidconv flip-method={flip_method} ! "
        f"video/x-raw, width=(int){display_width}, height=(int){display_height}, "
        f"format=(string)BGRx ! videoconvert ! "
        f"video/x-raw, format=(string)BGR ! appsink drop=1"
    )


def _find_camera_by_name(name_substring):
    """Search /sys/class/video4linux for a camera matching the given name."""
    v4l_path = Path("/sys/class/video4linux")
    if not v4l_path.exists():
        return None
    for dev_dir in sorted(v4l_path.iterdir()):
        name_file = dev_dir / "name"
        if name_file.exists():
            dev_name = name_file.read_text().strip()
            if name_substring.lower() in dev_name.lower():
                index_str = dev_dir.name.replace("video", "")
                try:
                    return int(index_str)
                except ValueError:
                    continue
    return None


class Camera:
    """Camera capture supporting both CSI (GStreamer) and USB cameras.

    Includes auto-reconnect for USB cameras that disconnect/re-enumerate.
    """

    def __init__(self, source=0, width=640, height=480, framerate=30,
                 use_csi=False, max_reconnect_attempts=10, reconnect_delay=2.0):
        self.source = source
        self.width = width
        self.height = height
        self.framerate = framerate
        self.use_csi = use_csi
        self.max_reconnect_attempts = max_reconnect_attempts
        self.reconnect_delay = reconnect_delay
        self.cap = None
        self._consecutive_failures = 0
        self._max_consecutive_failures = 5  # trigger reconnect after this many

    def _open_usb(self, source):
        """Open a USB camera with MJPEG mode."""
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.framerate)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def open(self):
        if self.use_csi:
            pipeline = gstreamer_pipeline(
                sensor_id=self.source,
                display_width=self.width,
                display_height=self.height,
                framerate=self.framerate,
            )
            self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        else:
            # Try configured source first, then scan all indices
            self.cap = self._open_usb(self.source)
            if self.cap is None or not self.cap.isOpened():
                logger.warning("Camera not found at index %d, scanning...", self.source)
                for idx in range(10):
                    if idx == self.source:
                        continue
                    cap = self._open_usb(idx)
                    if cap is not None:
                        ret, _ = cap.read()
                        if ret:
                            self.cap = cap
                            logger.info("Found camera at /dev/video%d", idx)
                            self.source = idx
                            break
                        cap.release()

        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError(
                f"Failed to open camera (source={self.source}, csi={self.use_csi})"
            )

        self._consecutive_failures = 0
        logger.info("Camera opened (source=%d, %dx%d)", self.source, self.width, self.height)
        return self

    def reconnect(self):
        """Attempt to reconnect to the USB camera.

        USB cameras can re-enumerate to a different /dev/videoN index
        after a disconnect. This method tries the original index first,
        then scans all indices 0-9 to find the camera.
        """
        logger.warning("Camera disconnected, attempting reconnect...")
        self.release()

        for attempt in range(1, self.max_reconnect_attempts + 1):
            # Try original source first
            indices_to_try = [self.source]

            # Scan other indices in case the device re-enumerated
            for i in range(10):
                if i not in indices_to_try:
                    indices_to_try.append(i)

            for idx in indices_to_try:
                cap = self._open_usb(idx)
                if cap is not None:
                    # Verify it can actually read a frame
                    ret, _ = cap.read()
                    if ret:
                        self.cap = cap
                        self._consecutive_failures = 0
                        if idx != self.source:
                            logger.info("Camera re-enumerated: /dev/video%d -> /dev/video%d",
                                        self.source, idx)
                            self.source = idx
                        logger.info("Camera reconnected (attempt %d, source=%d)", attempt, idx)
                        return True
                    cap.release()

            logger.warning("Reconnect attempt %d/%d failed, waiting %.1fs...",
                           attempt, self.max_reconnect_attempts, self.reconnect_delay)
            time.sleep(self.reconnect_delay)

        logger.error("Failed to reconnect after %d attempts", self.max_reconnect_attempts)
        return False

    def read(self):
        """Read a single frame with auto-reconnect on failure."""
        if self.cap is None:
            raise RuntimeError("Camera not opened. Call open() first.")

        ret, frame = self.cap.read()

        if ret:
            self._consecutive_failures = 0
            return True, frame

        self._consecutive_failures += 1

        if self._consecutive_failures >= self._max_consecutive_failures:
            logger.warning("Camera: %d consecutive read failures, reconnecting...",
                           self._consecutive_failures)
            if self.reconnect():
                return self.cap.read()
            return False, None

        return False, None

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
