"""Headless self-check (no camera, no window).

    python selftest.py                 # scripted hand through every case below
    python selftest.py --video a.mp4   # also run the real hand tracker on a clip

One synthetic hand (21 landmarks, through the real smoothing in tracking.HandFilter) is driven through:
  * the full cycle IDLE->CHARGING->CONVERGING->FUSED->FIRE->COOLDOWN->IDLE: fuse by pressing the fingers,
    fire by pinching the thumb onto both fingertips and letting go. The orb flies where the fingers point,
    runs every FIRE phase (launch, implode, silence, detonate, crater), the silence beat goes near-black,
    the explosion erases a crater, and the feed heals.
  * holding the pinch never fires; only letting go of an armed pinch does
  * a pinch already held when Purple forms doesn't arm until it's opened and made again
  * a one-frame pinch (tracking glitch) doesn't arm; losing the hand while armed doesn't fire
  * holding the fuse pose with the thumb resting never fires; opening the fingers doesn't cancel FUSED
  * FUSED fizzles after FUSED_TIMEOUT, and after FUSED_LOST_TIMEOUT without a hand
Key frames of the full cycle are saved to test_output/*.png.
"""
import argparse
import math
import os
import time

import cv2
import numpy as np

import config as C
from main import App, demo_background, draw_debug
from state import CHARGING, COOLDOWN, CONVERGING, FIRE, FUSED, IDLE
from tracking import HandFilter, OneEuro, fake_landmarks

OUT = "test_output"
W, H, DT = 1280, 720, 1 / 30
DIAG = math.hypot(W, H)
BG = demo_background(W, H)


class Rig:
    """One synthetic hand driven through the real HandFilter into an App, one frame per step()."""

    def __init__(self, palm=(640, 470)):
        self.app, self.filt = App(W, H), HandFilter()
        self.size = C.DEFAULT_HAND_SIZE * DIAG
        self.palm = np.float32(palm)
        self.t, self.seen, self.hand, self.times = 0.0, [IDLE], None, []

    def step(self, spread=0.15, pinch=False, visible=True):
        """spread: index-middle fingertip gap (hand sizes). pinch: thumb on both fingertips (release sign)."""
        hand = self.filt.update(fake_landmarks(self.palm, self.size, spread, pinch), self.t, DIAG) if visible else None
        t0 = time.perf_counter()
        out = self.app.step(BG, hand, DT)
        self.times.append((self.app.sm.state, time.perf_counter() - t0))
        self.t += DT
        self.hand = hand
        if self.seen[-1] != self.app.sm.state:
            self.seen.append(self.app.sm.state)
        return out

    @property
    def state(self):
        return self.app.sm.state

    def fuse(self, pinch=False):
        """Charge with a V, press the fingers together (optionally already pinching) until FUSED."""
        for _ in range(25):
            self.step(0.6)
        for _ in range(90):
            if self.state == FUSED:
                break
            self.step(0.15, pinch)
        assert self.state == FUSED, self.seen

    def hold(self, seconds, **kw):
        for _ in range(round(seconds / DT)):
            self.step(**kw)


def test_one_euro():
    rng = np.random.default_rng(0)
    f = OneEuro()
    raw = np.float32([0.5, 0.5]) + rng.normal(0, 0.003, (120, 2)).astype(np.float32)
    out = np.array([f(p, DT).copy() for p in raw])
    assert out[30:].std(0).max() < raw[30:].std(0).max() * 0.5, "One Euro filter should cut jitter at least in half"


def test_blue_needs_finger_up():
    app, filt = App(W, H), HandFilter()
    size, palm, t = C.DEFAULT_HAND_SIZE * DIAG, np.float32((640, 470)), 0.0
    for curled, spread in ((True, 0.6), (True, 0.15), (False, 0.6)):
        for _ in range(30):
            lms = fake_landmarks(palm, size, spread)
            if curled:                                # middle fingertip folded back onto the palm
                lms[C.MIDDLE_TIP] = lms[C.MIDDLE_MCP] + (0.05 * size, 0.1 * size)
            app.step(BG, filt.update(lms, t, DIAG), DT)
            t += DT
        if curled:
            assert app.sm.blue_charge == 0 and app.sm.state == CHARGING, \
                f"Blue showed (or fused) with the middle finger curled: {app.sm.blue_charge:.2f} {app.sm.state}"
    assert app.sm.blue_charge == 1.0, f"Blue didn't grow once the finger went up: {app.sm.blue_charge:.2f}"
    print(f"Blue hidden while its finger is curled (reach {app.sm.blue_reach:.2f} when up, needs >= {C.BLUE_FINGER_UP})")


def test_reaction_image():
    app = App(W, H)
    app.fx.reaction = np.full((H, W, 3), 255, np.uint8)       # white stand-in, so the test doesn't need the asset
    app.step(BG, None, DT, fire=True)
    shown = 0
    fire = C.LAUNCH_TIME + C.IMPLODE_TIME + C.SILENCE_TIME + C.DETONATE_TIME + C.CRATER_TIME
    for i in range(int((fire + C.REACTION_TIME + 1) / DT)):
        out = app.step(BG, None, DT)
        if app.fx.reaction_alpha() > 0:
            assert app.sm.state != FIRE, "image before the crater started healing"
            shown += 1
        if app.sm.state == COOLDOWN and app.sm.t_state > 0.9 * C.COOLDOWN_TIME:
            healed = out                              # crater nearly closed: the screen should be the image
    assert abs(shown * DT - C.REACTION_TIME) < 2 * DT, f"image shown {shown * DT:.2f}s, want {C.REACTION_TIME}s"
    corners = [healed[y:y + 20, x:x + 20].mean() for x in (10, W - 30) for y in (10, H - 30)]
    assert min(corners) > 200, f"the healed crater doesn't reveal a full-screen image: {corners}"
    print(f"reaction image: fills the screen behind the healing crater, shown {shown * DT:.2f}s")


def test_space_fire():
    app = App(W, H)
    app.step(BG, None, DT, fire=True)
    assert app.sm.state == FIRE and app.sm.shot_dir[1] < -0.99, "SPACE with no hand fires straight up"


def orbs_apart(app):
    """Blue and Red drawn far enough apart that their cores don't overlap (max red pulse included)."""
    b, r = app.sm.render_positions()
    gap = float(np.linalg.norm(b - r))
    return gap > (C.BLUE_RADIUS + C.RED_RADIUS * 1.18) * app.sm.size, gap


def test_full_cycle():
    rig, saved = Rig(palm=(640, 600)), {}
    rig.app.fx.reaction = None                        # checks the crater itself; the image has its own test
    cooldown_frame = shot = None
    phases, silence_mean = [], None
    lms = fake_landmarks(rig.palm, rig.size, 0.15)
    pointing = lms[[C.INDEX_TIP, C.MIDDLE_TIP]].mean(0) - lms[list(C.PALM)].mean(0)
    pointing /= np.linalg.norm(pointing)                # where the fingers point
    for i in range(500):
        s, ts = rig.state, rig.app.sm.t_state
        if i < 5:
            out = rig.step(visible=False)
        else:
            out = rig.step(0.6 if s in (IDLE, CHARGING) and i < 40 else 0.15,
                           pinch=s == FUSED and C.FUSE_ARM_TIME + 0.3 < ts < C.FUSE_ARM_TIME + 0.6)   # pinch, let go
        st = rig.state
        if st == CHARGING and rig.app.sm.t_state > 0.6:
            ok, gap = orbs_apart(rig.app)
            assert ok, f"Blue and Red overlap while charging (gap {gap:.0f} px)"
        if st == CONVERGING and rig.app.sm.converge < 0.3 and rig.app.sm.t_state > 0.15:
            ok, gap = orbs_apart(rig.app)
            assert ok, f"Blue and Red overlap early in converging (gap {gap:.0f} px)"
        phase, p = rig.app.sm.phase()
        if phase and phase not in phases:
            phases.append(phase)
        if phase == "silence" and p > 0.5:
            silence_mean = out.mean()
        if st == COOLDOWN and cooldown_frame is None:
            cooldown_frame, shot = out, (rig.app.sm.shot_origin, rig.app.sm.shot_dir, rig.app.sm.explode_pos)
        key = f"FIRE_{phase}" if phase else f"{st}_{'mid' if rig.app.sm.t_state > 0.15 else 'start'}"
        if key not in saved:
            saved[key] = out.copy()
            draw_debug(saved[key], rig.app, rig.hand, 0.0)
        if len(rig.seen) >= 7:
            break

    os.makedirs(OUT, exist_ok=True)
    for i, (k, img) in enumerate(saved.items()):
        cv2.imwrite(os.path.join(OUT, f"{i:02d}_{k}.png"), img)
    cv2.imwrite(os.path.join(OUT, "99_final.png"), out)

    assert rig.seen[:7] == [IDLE, CHARGING, CONVERGING, FUSED, FIRE, COOLDOWN, IDLE], rig.seen
    assert phases == ["launch", "implode", "silence", "detonate", "crater"], phases
    assert silence_mean is not None and silence_mean < 0.15 * BG.mean(), f"silence not dark ({silence_mean})"
    o, d, boom = shot
    assert float(np.dot(d, pointing)) > 0.99, f"shot direction {d} != finger direction {pointing}"
    want = np.clip(o + d * C.EXPLODE_DISTANCE * rig.size, 0, (W - 1, H - 1))
    assert np.allclose(boom, want, atol=1), f"exploded at {boom}, expected {want}"
    # The crater swallows the whole frame: every region is near-black when cooldown starts...
    for cx, cy in ((60, 60), (W - 60, H - 60), (W // 2, H // 2)):
        crop = cooldown_frame[cy - 30:cy + 30, cx - 30:cx + 30]
        assert crop.mean() < 0.3 * BG.mean(), f"({cx}, {cy}) not erased (mean {crop.mean():.0f})"
    x, y = int(W * 0.3), int(H * 0.6)
    patch = cooldown_frame[y - 10:y + 10, x - 10:x + 10]
    assert patch.mean() < 0.4 * BG[y - 10:y + 10, x - 10:x + 10].mean(), f"path not erased (mean {patch.mean():.0f})"
    # ...and healed back (close to the background) once we're back in IDLE.
    diff = np.abs(out[y - 10:y + 10, x - 10:x + 10].astype(int) - BG[y - 10:y + 10, x - 10:x + 10]).mean()
    assert diff < 25, f"void did not heal (diff {diff:.0f})"
    print(f"full cycle, pinch + let go: {' -> '.join(rig.seen)}; FIRE phases {' -> '.join(phases)}; "
          f"silence at {silence_mean / BG.mean():.0%} brightness; crater erased and healed")
    for st in (CHARGING, CONVERGING, FUSED, FIRE, COOLDOWN):
        ms = np.array([dt for s, dt in rig.times[5:] if s == st]) * 1000
        print(f"  render {st:10s} mean {ms.mean():5.1f} ms  max {ms.max():5.1f} ms")


def test_pinch_held_through_fuse():
    rig = Rig()
    rig.fuse(pinch=True)                              # pinching while fusing (a natural slip)
    rig.hold(1.0, pinch=True)
    assert rig.state == FUSED, f"a pinch carried over from the fuse fired: {rig.seen}"
    rig.hold(0.2)                                     # open the pinch: it never armed, so no fire...
    assert rig.state == FUSED, f"letting go of a pinch carried over from the fuse fired: {rig.seen}"
    rig.hold(1.0, pinch=True)                         # ...pinch again and hold: arms, but holding never fires
    assert rig.state == FUSED and rig.app.sm.pinch_armed, f"holding the pinch fired or didn't arm: {rig.seen}"
    rig.hold(0.3)                                     # let go: fires
    assert rig.seen[-2:] == [FUSED, FIRE], rig.seen
    print("pinch held through the fuse doesn't arm; a new pinch arms, holding it doesn't fire, letting go does")


def test_glitch_and_resting_thumb():
    rig = Rig()
    rig.fuse()
    rig.hold(0.6)
    rig.step(pinch=True)                              # one-frame tracking glitch
    rig.hold(0.3)
    assert rig.state == FUSED, f"a one-frame pinch fired: {rig.seen}"
    rig.hold(1.5)                                     # fuse pose, thumb resting
    rig.hold(1.5, spread=0.8)                         # fingers opened wide
    assert rig.state == FUSED, f"resting thumb / open fingers fired or cancelled: {rig.seen}"
    print(f"one-frame pinch and resting thumb: no fire; pinch at rest {rig.hand.pinch:.2f} vs arm < {C.PINCH_RATIO}")

    rig = Rig()
    rig.fuse()
    rig.hold(0.6)
    rig.hold(0.3, pinch=True)                         # armed...
    assert rig.app.sm.pinch_armed, "pinch didn't arm"
    while rig.state == FUSED:
        rig.step(visible=False)                       # ...then the hand drops out of tracking
    assert FIRE not in rig.seen and rig.state == IDLE, f"losing the hand while armed fired: {rig.seen}"
    print("hand lost while armed: Purple fizzles, no fire")


def test_fused_timeout_and_lost():
    rig = Rig()
    rig.fuse()
    start = rig.t - rig.app.sm.t_state
    for k in range(int((C.FUSED_TIMEOUT + 1) / DT)):
        rig.step(min(0.15 + 0.03 * k, 0.8))           # fingers slowly open wide: must not cancel
        if rig.state != FUSED:
            break
    held = rig.t - start
    assert rig.seen[-2:] == [FUSED, IDLE] and held >= C.FUSED_TIMEOUT, f"{rig.seen} after {held:.2f}s"

    rig = Rig()
    rig.fuse()
    lost_at = rig.t
    while rig.state == FUSED and rig.t - lost_at < 2:
        rig.step(visible=False)
    gone = rig.t - lost_at
    assert rig.state == IDLE and C.FUSED_LOST_TIMEOUT <= gone < C.FUSED_LOST_TIMEOUT + 0.1, f"{rig.seen} {gone:.2f}s"
    print(f"FUSED fizzles after {held:.1f}s with fingers open (timeout {C.FUSED_TIMEOUT}), "
          f"and {gone:.2f}s after the hand is lost (limit {C.FUSED_LOST_TIMEOUT})")


def test_video(path):
    """Real tracker on a clip. Frames are preloaded so the timing is tracking + effects, not video decoding."""
    from tracking import HandTracker
    cap = cv2.VideoCapture(path)
    assert cap.isOpened(), path
    frames = []
    while len(frames) < 150:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.flip(frame, 1))
    tracker, app, found, ratios, pinches = HandTracker(), App(frames[0].shape[1], frames[0].shape[0]), 0, [], []
    t0 = prev = time.perf_counter()
    for n, frame in enumerate(frames):
        now = time.perf_counter()
        dt, prev = max(now - prev, 1e-3), now
        hand = tracker.update(frame, now - t0)
        if hand is not None:
            found += 1
            ratios.append(hand.finger_ratio)
            pinches.append(hand.pinch)
        out = app.step(frame, hand, dt)
        if n % 30 == 15:
            draw_debug(out, app, hand, 0.0)
            cv2.imwrite(os.path.join(OUT, f"video_{n:03d}.png"), out)
    fps = len(frames) / (time.perf_counter() - t0)
    tracker.close()
    print(f"video: {len(frames)} frames, hand in {found / len(frames):.0%}, finger ratio "
          f"{np.min(ratios):.2f}-{np.max(ratios):.2f}, pinch {np.min(pinches):.2f}-{np.max(pinches):.2f}, "
          f"tracking+effects {fps:.1f} fps, last state {app.sm.state}")
    assert found > len(frames) // 2, "tracker should see a hand in most frames of the test clip"
    assert min(pinches) > C.PINCH_RATIO, "a real hand NOT making the sign should never read as a pinch"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    args = ap.parse_args()
    test_one_euro()
    test_space_fire()
    test_blue_needs_finger_up()
    test_reaction_image()
    test_full_cycle()
    test_pinch_held_through_fuse()
    test_glitch_and_resting_thumb()
    test_fused_timeout_and_lost()
    if args.video:
        test_video(args.video)
    print(f"OK - frames saved in {OUT}/")
