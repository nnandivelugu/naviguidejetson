import logging
import subprocess
import threading
from queue import Queue, Empty

logger = logging.getLogger(__name__)


class AudioFeedback:
    """Text-to-speech feedback engine using espeak.

    Uses espeak (pre-installed on most Jetson systems) for low-latency
    speech synthesis. Runs TTS in a background thread to avoid blocking
    the detection loop.
    """

    def __init__(self, speech_rate=175, volume=100, voice="en"):
        self.speech_rate = speech_rate
        self.volume = volume
        self.voice = voice
        self._queue = Queue(maxsize=5)
        self._worker = None
        self._running = False

    def start(self):
        """Start the background TTS worker thread."""
        self._running = True
        self._worker = threading.Thread(target=self._process_queue, daemon=True)
        self._worker.start()
        logger.info("Audio feedback engine started")
        return self

    def stop(self):
        """Stop the background TTS worker."""
        self._running = False
        if self._worker is not None:
            self._worker.join(timeout=2.0)
        logger.info("Audio feedback engine stopped")

    def announce(self, text):
        """Queue a message for TTS. Drops message if queue is full."""
        try:
            self._queue.put_nowait(text)
            logger.info("[QUEUED] %s", text)
        except Exception:
            logger.warning("[DROPPED] Queue full, dropped: %s", text)

    def announce_detection(self, item):
        """Build and queue a natural-language announcement for a detection.

        Args:
            item: Dict from ObjectPrioritizer.prioritize() containing
                  detection, distance, direction, danger_level.
        """
        det = item["detection"]
        distance = item["distance"]
        direction = item["direction"]
        name = det.class_name

        # Build natural phrase
        if distance == "very close":
            urgency = "Warning!"
            msg = f"{urgency} {name} {direction}, very close"
        elif distance == "close":
            msg = f"{name} {direction}, close"
        elif distance == "nearby":
            msg = f"{name} {direction}"
        else:
            msg = f"{name} {direction}, far"

        self.announce(msg)

    def _process_queue(self):
        """Background worker that speaks queued messages."""
        while self._running:
            try:
                text = self._queue.get(timeout=0.5)
            except Empty:
                continue

            try:
                logger.info("[SPEAKING] %s", text)
                result = subprocess.run(
                    [
                        "espeak",
                        "-s", str(self.speech_rate),
                        "-a", str(self.volume),
                        "-v", self.voice,
                        text,
                    ],
                    timeout=5,
                    capture_output=True,
                )
                if result.returncode != 0:
                    logger.error("[TTS FAIL] espeak returned %d: %s",
                                 result.returncode, result.stderr.decode().strip())
                else:
                    logger.info("[SPOKEN] %s", text)
            except FileNotFoundError:
                logger.error(
                    "espeak not found. Install with: sudo apt-get install espeak"
                )
                self._running = False
            except subprocess.TimeoutExpired:
                logger.warning("TTS timed out for: %s", text)
            except Exception:
                logger.exception("TTS error")

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
