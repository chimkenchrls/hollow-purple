"""Hollow Purple webcam VFX.

    python main.py                 # webcam
    python main.py --mouse         # no camera: mouse = hand, left button = press fingers, right = pinch (let go fires)
    python main.py --video a.mp4   # run on a recorded clip (loops)

Keys: SPACE fire | S swap fingers | D debug | R record | Q/ESC quit
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

import config as C
from effects import Effects
from state import StateMachine

WINDOW = "Hollow Purple"


class App:
    """Per-frame glue: hand -> state machine -> effects. No camera/window code, so selftest.py can drive it."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.sm = StateMachine()
        self.fx = Effects(w, h)

    def step(self, frame, hand, dt, fire=False):
        events = self.sm.update(hand, dt, self.w, self.h, fire)
        return self.fx.render(frame, self.sm, events, dt)


def demo_background(w, h):
    """Stand-in 'camera feed' for --mouse mode: a gradient with a grid, so you can see it get erased."""
    y, x = np.mgrid[0:h, 0:w]
    img = np.empty((h, w, 3), np.uint8)
    img[..., 0] = 70 + 90 * y / h
    img[..., 1] = 40 + 70 * x / w
    img[..., 2] = 60
    img[(x % 80 < 2) | (y % 80 < 2)] = (140, 140, 140)
    for i, line in enumerate(("--mouse demo: the mouse is your hand. HOLD the left button to press the fingers",
                              "together until it fuses, then hold the RIGHT button (pinch) and LET GO to fire, or SPACE.")):
        cv2.putText(img, line, (40, h - 80 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 230), 2, cv2.LINE_AA)
    return img


def draw_debug(img, app, hand, fps):
    sm = app.sm
    fingers = pinch = "-"
    if hand is not None:
        for x, y in hand.landmarks.astype(int):
            cv2.circle(img, (x, y), 3, (0, 255, 0), -1)
        blue, red = (hand.index, hand.middle) if sm.swap else (hand.middle, hand.index)
        cv2.circle(img, tuple(blue.astype(int)), 10, (255, 160, 60), 2)
        cv2.circle(img, tuple(red.astype(int)), 10, (60, 60, 255), 2)
        cv2.circle(img, tuple(hand.thumb.astype(int)), 10, (0, 255, 255), 2)
        d = sm.finger_dir()
        if d is not None:                          # where a shot would go
            tip = ((hand.index + hand.middle) / 2).astype(int)
            cv2.arrowedLine(img, tuple(tip), tuple((tip + d * hand.size).astype(int)), (0, 255, 255), 2)
        fingers = f"{hand.finger_ratio:.2f}"
        pinch = f"{hand.pinch:.2f}"
    ready = ("ARMED: let go to fire" if sm.pinch_armed else "ready" if sm.pinch_ready
             else "open the pinch first" if sm.state == "FUSED" else "")
    lines = [f"FPS {fps:.1f}",
             f"state {sm.state}  {sm.t_state:.1f}s",
             f"fingers {fingers} hand sizes  (converge < {C.CONVERGE_RATIO}, release > {C.CONVERGE_RELEASE_RATIO})",
             f"converge {sm.converge:.2f}",
             f"pinch {pinch} hand sizes  (arm < {C.PINCH_RATIO}, fire > {C.PINCH_RELEASE_RATIO}, held {sm.pinch_time:.2f}s)  {ready}",
             f"blue = {'index' if sm.swap else 'middle'} finger, reach "
             f"{'-' if sm.blue_reach is None else f'{sm.blue_reach:.2f}'} (up >= {C.BLUE_FINGER_UP})"
             f"   particles {len(app.fx.parts)}"]
    for i, line in enumerate(lines):
        cv2.putText(img, line, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, line, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)


def list_cameras():
    """[(index, name)] of the cameras that can deliver video.

    Linux: read from /sys without turning any camera on. Each webcam appears there twice (a video node and
    a metadata node); only the node whose `index` file says 0 carries video. Elsewhere: try opening 0-4.
    """
    sysfs = "/sys/class/video4linux"
    if os.path.isdir(sysfs):
        cams = []
        for dev in os.listdir(sysfs):
            try:
                with open(f"{sysfs}/{dev}/index") as f:
                    node = f.read().strip()
                with open(f"{sysfs}/{dev}/name") as f:
                    name = f.read().strip().split(":")[0]   # names often read "Model: Model"
            except OSError:
                continue
            if dev.startswith("video") and node == "0":
                cams.append((int(dev[5:]), name))   # /dev/videoN is OpenCV camera index N
        return sorted(cams)
    cams = []
    for i in range(5):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            cams.append((i, f"Camera {i}"))
        cap.release()
    return cams


def choose_camera(cams):
    """Ask which camera to use when there's more than one (first one if nobody is at the keyboard)."""
    if not cams:
        sys.exit("No camera found. Use --mouse or --video to run without one.")
    if len(cams) == 1 or not sys.stdin.isatty():
        return cams[0][0]
    print("Cameras found:")
    for n, (i, name) in enumerate(cams, 1):
        print(f"  {n}) {name}  (--camera {i})")
    while True:
        answer = input(f"Which camera? [1-{len(cams)}, Enter = 1]: ").strip()
        if not answer:
            return cams[0][0]
        if answer.isdigit() and 1 <= int(answer) <= len(cams):
            return cams[int(answer) - 1][0]
        print("Please type one of the numbers above.")


def open_source(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            sys.exit(f"Could not open video: {args.video}")
        return cap
    if args.mouse:
        return None
    if args.camera is None:
        args.camera = choose_camera(list_cameras())
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # many webcams only do 720p30 in MJPG
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.FRAME_H)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}. Run without --camera to pick from a list, "
                 "or use --mouse to test without a camera.")
    return cap


def start_recording(w, h, fps):
    os.makedirs("recordings", exist_ok=True)
    path = os.path.join("recordings", time.strftime("hollow_purple_%Y%m%d_%H%M%S.mp4"))
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        print("Could not start recording (no mp4 encoder available).")
        return None
    print("Recording ->", path)
    return writer


class Session:
    """One running effect: capture -> track -> effects -> overlays, plus key handling.
    Shared by the desktop window (main below) and the browser version (server.py)."""

    def __init__(self, args, window=None):
        self.args = args
        self.cap = open_source(args)
        self.background = demo_background(C.FRAME_W, C.FRAME_H) if self.cap is None else None
        if args.mouse:
            from tracking import MouseTracker
            self.tracker = MouseTracker(window)
        else:
            from tracking import HandTracker
            self.tracker = HandTracker()
        self.app = self.writer = None
        self.debug, self.fps, self.failures = False, 30.0, 0
        self.last_state, self.last_note = None, (None, 0.0)
        self.t0 = self.prev = time.perf_counter()

    def read(self):
        if self.cap is None:
            return self.background
        while True:
            ok, frame = self.cap.read()
            if ok:
                self.failures = 0
                # Mirror the view so it feels like a mirror.
                return cv2.flip(frame, 1)
            self.failures += 1
            if self.failures > 5:
                sys.exit("Video source stopped producing frames.")
            if self.args.video:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)   # loop the clip

    def step(self, key=None):
        """Produce the next output frame. key: one of ' ', 's', 'd', 'r' or None."""
        frame = self.read()
        if self.app is None:
            self.app = App(frame.shape[1], frame.shape[0])
        app = self.app
        now = time.perf_counter()
        dt = min(now - self.prev, 0.1)        # clamp: a stall (e.g. window drag) shouldn't teleport particles
        self.prev = now
        self.fps = 0.9 * self.fps + 0.1 / max(dt, 1e-3)

        hand = self.tracker.update(frame, now - self.t0)
        out = app.step(frame, hand, dt, fire=key == " ")
        if self.debug:
            self.log(app.sm, now - self.t0)
        if key == "s":
            app.sm.swap = not app.sm.swap
        elif key == "d":
            self.debug = not self.debug
        elif key == "r":
            self.toggle_recording()

        if self.writer is not None:
            self.writer.write(out)            # recorded before the debug/REC overlays
        if self.debug:
            draw_debug(out, app, hand, self.fps)
        if self.writer is not None:
            cv2.circle(out, (app.w - 40, 40), 12, (0, 0, 255), -1)
            cv2.putText(out, "REC", (app.w - 110, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        return out

    def log(self, sm, t):
        """Debug mode: print every state change, and why the pinch didn't fire."""
        pinch = "-" if sm.pinch is None else f"{sm.pinch:.2f}"
        info = f"fingers {'-' if sm.ratio is None else f'{sm.ratio:.2f}'}, pinch {pinch} (arms < {C.PINCH_RATIO}, fires > {C.PINCH_RELEASE_RATIO} once armed)"
        if sm.state != self.last_state:
            print(f"[{t:7.2f}s] -> {sm.state:10s} {info}")
            self.last_state = sm.state
        note, last_t = self.last_note
        if sm.fire_note and (sm.fire_note != note or t - last_t > 1.0):   # don't spam every frame
            print(f"[{t:7.2f}s]    no fire: {sm.fire_note}; {info}")
            self.last_note = (sm.fire_note, t)

    def toggle_recording(self):
        if self.writer is None:
            self.writer = start_recording(self.app.w, self.app.h, round(min(max(self.fps, 10), 60)))
        else:
            self.writer.release()
            self.writer = None
            print("Recording saved.")

    def close(self):
        if self.writer is not None:
            self.writer.release()
        if self.cap is not None:
            self.cap.release()
        self.tracker.close()


def source_args(ap):
    ap.add_argument("--video", help="run on a video file instead of the webcam")
    ap.add_argument("--camera", type=int, default=C.CAMERA_INDEX,
                    help="camera index (skip the startup question); see the list it prints")
    return ap


def main():
    ap = source_args(argparse.ArgumentParser(description="Hollow Purple webcam VFX"))
    ap.add_argument("--mouse", action="store_true", help="no hand tracking: mouse = hand, left button = press fingers, right button = pinch (let go to fire)")
    args = ap.parse_args()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)   # before Session: --mouse attaches to this window
    session = Session(args, WINDOW)
    key = None
    try:
        while True:
            cv2.imshow(WINDOW, session.step(key))
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break                         # Q/ESC, or the window was closed with its X button
            key = chr(k).lower() if k != 255 else None
    finally:
        session.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
