"""Hand tracking: MediaPipe Tasks HandLandmarker (one hand) + smoothing + hand size + finger distances.

Run `python tracking.py` to just download the model.
"""
import math
import os
import threading
import urllib.request
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

import config as C


def ensure_model(path=C.MODEL_PATH, url=C.MODEL_URL):
    """Download hand_landmarker.task into ./models the first time."""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"Downloading hand model -> {path}")
    tmp = path + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)  # rename only when complete, so an interrupted download never leaves a broken model
    return path


@dataclass
class Hand:
    index: np.ndarray               # smoothed index fingertip, pixels
    middle: np.ndarray              # smoothed middle fingertip, pixels
    thumb: np.ndarray               # smoothed thumb tip, pixels (the release sign)
    palm: np.ndarray                # smoothed palm center, pixels (gives the finger direction)
    size: float                     # hand size in pixels: wrist -> middle knuckle
    landmarks: np.ndarray           # 21x2 raw landmark pixels (debug view)

    @property
    def finger_ratio(self):
        """Index-to-middle fingertip distance in hand sizes: ~0.3 pressed together, 0.6+ in a V."""
        return float(np.linalg.norm(self.index - self.middle)) / self.size

    def reach(self, tip):
        """A fingertip's distance from the wrist in hand sizes: ~1.9 with the finger straight, ~1.0 curled."""
        return float(np.linalg.norm(tip - self.landmarks[C.WRIST])) / self.size

    @property
    def pinch(self):
        """Release sign: the thumb's distance to the FARTHER of the index and middle tips, in hand sizes.
        Small only when the thumb touches both, about 0.2; with the thumb resting it's 0.6+."""
        return max(float(np.linalg.norm(self.thumb - self.index)),
                   float(np.linalg.norm(self.thumb - self.middle))) / self.size


class OneEuro:
    """One Euro filter (Casiez et al. 2012) for a 2D point.

    A plain moving average forces a trade-off: smooth = laggy, responsive = jittery.
    The One Euro filter is a low-pass filter whose cutoff frequency RISES WITH SPEED:
      * point still  -> low cutoff  -> heavy smoothing, tracking noise disappears
      * point moving -> high cutoff -> almost no smoothing, so the orb doesn't trail behind
    """

    def __init__(self):
        self.x = None
        self.dx = np.zeros(2, np.float32)

    @staticmethod
    def _alpha(cutoff, dt):
        # EMA weight equivalent to a first-order low-pass filter at `cutoff` Hz
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, dt):
        if self.x is None or dt <= 0:
            self.x = x.copy()
            return self.x
        a_d = self._alpha(C.EURO_D_CUTOFF, dt)
        self.dx = a_d * (x - self.x) / dt + (1 - a_d) * self.dx
        cutoff = C.EURO_MIN_CUTOFF + C.EURO_BETA * float(np.linalg.norm(self.dx))
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x


class _Smoother:
    """One Euro-smooths one tracked point (for drawing). Restarts after the hand has been gone a while."""

    def __init__(self):
        self.filt, self.last_t = OneEuro(), None

    def update(self, raw_px, t, diag):
        if self.last_t is None or t - self.last_t > C.HAND_RESET_GAP:
            self.filt = OneEuro()           # hand (re)appeared: don't glide over from where it vanished
        dt = 0.0 if self.last_t is None else t - self.last_t
        self.last_t = t
        # Filter in diagonal units so the EURO_* constants don't depend on resolution.
        return self.filt(np.asarray(raw_px, np.float32) / diag, dt) * diag


class HandFilter:
    """Raw 21 landmarks -> Hand. Shared by the webcam, --mouse and the self-test."""

    def __init__(self):
        self.index, self.middle, self.thumb, self.palm = _Smoother(), _Smoother(), _Smoother(), _Smoother()
        self.size = self.last_t = None

    def update(self, lms, t, diag):
        lms = np.asarray(lms, np.float32)
        if self.last_t is None or t - self.last_t > C.HAND_RESET_GAP:
            self.size = None                # hand just (re)appeared: measure its size afresh
        self.last_t = t
        # Hand size: the wrist -> middle-knuckle bone barely changes shape, so its on-screen length tells us
        # how far the hand is from the camera. Dividing by it makes thresholds work near and far.
        raw = float(np.linalg.norm(lms[C.WRIST] - lms[C.MIDDLE_MCP]))
        self.size = raw if self.size is None else self.size + C.SIZE_SMOOTH * (raw - self.size)
        size = max(self.size, 1.0)

        index = self.index.update(lms[C.INDEX_TIP], t, diag)
        middle = self.middle.update(lms[C.MIDDLE_TIP], t, diag)
        thumb = self.thumb.update(lms[C.THUMB_TIP], t, diag)
        palm = self.palm.update(lms[list(C.PALM)].mean(axis=0), t, diag)
        return Hand(index, middle, thumb, palm, size, lms)


def fake_landmarks(palm, size, spread, pinch=False):
    """Synthetic 21 landmarks for an upright hand (for --mouse and the self-test).
    palm: (x, y) px, size: hand size px, spread: horizontal fingertip gap in hand sizes,
    pinch: thumb tip on the index + middle fingertips (the release sign) instead of resting beside the palm."""
    p = np.asarray(palm, np.float32)
    lms = np.repeat((p + (0, 0.55 * size))[None], 21, axis=0)      # unused points sit on the wrist
    lms[C.MIDDLE_MCP] = lms[C.WRIST] + (0, -size)
    lms[5] = lms[C.MIDDLE_MCP] + (-0.22 * size, 0.03 * size)       # index knuckle
    lms[17] = lms[C.MIDDLE_MCP] + (0.45 * size, 0.12 * size)       # pinky knuckle
    tips = lms[C.MIDDLE_MCP] + (-0.11 * size, -0.85 * size)
    lms[C.INDEX_TIP] = tips + (-spread / 2 * size, 0.05 * size)     # the middle finger is a bit longer
    lms[C.MIDDLE_TIP] = tips + (spread / 2 * size, -0.05 * size)
    lms[C.THUMB_TIP] = tips + (0, 0.12 * size) if pinch else lms[5] + (-0.4 * size, 0.1 * size)
    return lms


class HandTracker:
    """Wraps HandLandmarker. update(mirrored_bgr_frame, t) -> Hand or None.

    Uses LIVE_STREAM mode: detect_async() returns immediately and MediaPipe runs the model (~25 ms on a
    laptop CPU) on its own thread while we render. Synchronous VIDEO mode would ADD those 25 ms to every
    frame (~20 fps); overlapping them keeps us at 30+. The cost: landmarks are about one frame old.
    """

    def __init__(self):
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=1,
            min_hand_detection_confidence=C.MIN_DETECTION_CONF,
            min_hand_presence_confidence=C.MIN_PRESENCE_CONF,
            min_tracking_confidence=C.MIN_TRACKING_CONF,
            result_callback=self._on_result,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.filter = HandFilter()
        self.last_ts = -1
        self.lock = threading.Lock()
        self.latest = None          # newest (result, timestamp_ms) from the callback, not yet consumed
        self.hand = None

    def _on_result(self, result, image, ts_ms):
        # Runs on MediaPipe's thread: just hand the result over.
        with self.lock:
            self.latest = (result, ts_ms)

    def update(self, frame, t):
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (C.TRACK_WIDTH, round(h * C.TRACK_WIDTH / w))) if w > C.TRACK_WIDTH else frame
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        ts = max(int(t * 1000), self.last_ts + 1)  # MediaPipe demands strictly increasing timestamps
        self.last_ts = ts
        self.landmarker.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        # (If the model is still busy with the previous frame, MediaPipe drops this one.)

        with self.lock:
            latest, self.latest = self.latest, None
        if latest is not None:     # only smooth/differentiate on NEW results, at THEIR timestamp
            res, ts_ms = latest
            if res.hand_landmarks:
                # Landmarks are normalized 0..1, so they map straight back to the full-size frame.
                lms = [[p.x * w, p.y * h] for p in res.hand_landmarks[0]]
                self.hand = self.filter.update(lms, ts_ms / 1000, math.hypot(w, h))
            else:
                self.hand = None
        return self.hand

    def close(self):
        self.landmarker.close()


class MouseTracker:
    """--mouse demo: the mouse moves a synthetic hand. Hold the LEFT button to press the fingers together;
    hold the RIGHT button to pinch (thumb on both fingertips) and let go to fire."""

    def __init__(self, window):
        self.mouse, self.pressed, self.pinch = None, False, False
        self.spread, self.last_t = 0.6, None
        self.filter = HandFilter()
        cv2.setMouseCallback(window, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pressed = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.pressed = False
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.pinch = True
        elif event == cv2.EVENT_RBUTTONUP:
            self.pinch = False

    def update(self, frame, t):
        if self.mouse is None:
            return None
        h, w = frame.shape[:2]
        diag = math.hypot(w, h)
        dt = 0.0 if self.last_t is None else t - self.last_t
        self.last_t = t
        target = 0.15 if self.pressed else 0.6           # gap between the fake fingertips, in hand sizes
        self.spread += (target - self.spread) * min(1.0, dt * 15)   # fingers close over ~0.1 s, like a real press
        size = C.DEFAULT_HAND_SIZE * diag
        return self.filter.update(fake_landmarks(self.mouse, size, self.spread, self.pinch), t, diag)

    def close(self):
        pass


if __name__ == "__main__":
    print("Model ready:", ensure_model())
