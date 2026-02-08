import time

# Danger levels: higher = more urgent to announce
# Objects are grouped by how critical they are for blind navigation safety
DANGER_LEVELS = {
    # HIGH DANGER - immediate collision / safety risk
    "person": 5,
    "bicycle": 5,
    "car": 5,
    "motorcycle": 5,
    "bus": 5,
    "truck": 5,
    "train": 5,
    "fire hydrant": 4,
    "stop sign": 4,
    "dog": 4,
    "cat": 3,
    "horse": 4,

    # MEDIUM DANGER - obstacles
    "bench": 3,
    "chair": 3,
    "potted plant": 3,
    "dining table": 3,
    "couch": 3,
    "bed": 2,
    "toilet": 2,
    "suitcase": 3,
    "backpack": 2,
    "umbrella": 2,
    "handbag": 2,
    "skateboard": 3,
    "parking meter": 3,

    # LOW DANGER - informational
    "traffic light": 3,
    "tv": 1,
    "laptop": 1,
    "cell phone": 1,
    "book": 1,
    "clock": 1,
    "bottle": 2,
    "cup": 1,
    "fork": 1,
    "knife": 2,
    "scissors": 2,
    "refrigerator": 2,
    "oven": 2,
    "microwave": 1,
    "sink": 1,
}

DEFAULT_DANGER_LEVEL = 2


def estimate_distance(detection, frame_height):
    """Estimate rough distance category based on bounding box size.

    Uses the ratio of bounding box height to frame height as a proxy
    for distance. Larger boxes = closer objects.

    Returns:
        str: "very close", "close", "nearby", or "far"
        float: raw ratio for sorting
    """
    bbox_ratio = detection.height / frame_height

    if bbox_ratio > 0.6:
        return "very close", bbox_ratio
    elif bbox_ratio > 0.35:
        return "close", bbox_ratio
    elif bbox_ratio > 0.15:
        return "nearby", bbox_ratio
    else:
        return "far", bbox_ratio


def estimate_direction(detection, frame_width):
    """Estimate horizontal direction of the object relative to the user.

    Divides frame into three zones: left, center, right.

    Returns:
        str: "left", "ahead", or "right"
    """
    relative_x = detection.center_x / frame_width

    if relative_x < 0.33:
        return "left"
    elif relative_x > 0.66:
        return "right"
    else:
        return "ahead"


class ObjectPrioritizer:
    """Ranks detected objects by urgency and manages announcement cooldowns.

    Prevents audio spam by enforcing per-object cooldown periods and
    limiting the number of announcements per cycle.
    """

    def __init__(self, cooldown_seconds=3.0, max_announcements=3,
                 close_cooldown_seconds=1.5):
        self.cooldown_seconds = cooldown_seconds
        self.close_cooldown_seconds = close_cooldown_seconds
        self.max_announcements = max_announcements
        # Track last announcement time per (class_name, direction) pair
        self._last_announced = {}

    def prioritize(self, detections, frame_width, frame_height):
        """Sort and filter detections by priority for announcement.

        Args:
            detections: List of Detection objects.
            frame_width: Camera frame width in pixels.
            frame_height: Camera frame height in pixels.

        Returns:
            List of dicts with keys: detection, distance, distance_ratio,
            direction, danger_level, priority_score. Sorted by priority
            (highest first), limited to max_announcements, with cooldown
            filtering applied.
        """
        now = time.time()
        scored = []

        for det in detections:
            distance_label, distance_ratio = estimate_distance(det, frame_height)
            direction = estimate_direction(det, frame_width)
            danger = DANGER_LEVELS.get(det.class_name, DEFAULT_DANGER_LEVEL)

            # Priority = danger_level * closeness * confidence
            # Closer objects (higher ratio) get higher priority
            priority_score = danger * distance_ratio * det.confidence

            scored.append({
                "detection": det,
                "distance": distance_label,
                "distance_ratio": distance_ratio,
                "direction": direction,
                "danger_level": danger,
                "priority_score": priority_score,
            })

        # Sort by priority (highest first)
        scored.sort(key=lambda x: x["priority_score"], reverse=True)

        # Apply cooldown filtering
        announcements = []
        for item in scored:
            key = (item["detection"].class_name, item["direction"])

            # Use shorter cooldown for very close / close objects
            if item["distance"] in ("very close", "close"):
                cooldown = self.close_cooldown_seconds
            else:
                cooldown = self.cooldown_seconds

            last_time = self._last_announced.get(key, 0)
            if now - last_time >= cooldown:
                announcements.append(item)
                self._last_announced[key] = now

            if len(announcements) >= self.max_announcements:
                break

        # Clean up stale entries (older than 30s)
        stale_keys = [
            k for k, t in self._last_announced.items() if now - t > 30
        ]
        for k in stale_keys:
            del self._last_announced[k]

        return announcements
