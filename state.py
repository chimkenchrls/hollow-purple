"""The technique's state machine: IDLE -> CHARGING -> CONVERGING -> FUSED -> FIRE -> COOLDOWN -> IDLE.

One hand: Blue sits on the middle fingertip, Red on the index fingertip (`swap` flips them).
Press them together to fuse Purple; pinch the thumb onto both fingertips, then let go to fire it.
FIRE is a timed sequence (see phase()): launch -> implode -> silence -> detonate -> crater; COOLDOWN heals.
update() returns one-shot event names ("fuse", "fire", "detonate", "cooldown", "dissipate") so effects.py
can trigger bursts, flashes and shakes exactly once.
"""
import math

import numpy as np

import config as C

IDLE, CHARGING, CONVERGING, FUSED, FIRE, COOLDOWN = "IDLE", "CHARGING", "CONVERGING", "FUSED", "FIRE", "COOLDOWN"
PHASES = ("launch", "implode", "silence", "detonate", "crater")


def _phase_times():
    return C.LAUNCH_TIME, C.IMPLODE_TIME, C.SILENCE_TIME, C.DETONATE_TIME, C.CRATER_TIME


def _norm(v):
    return float(np.linalg.norm(v))


class StateMachine:
    def __init__(self):
        self.state, self.t_state = IDLE, 0.0
        self.swap = False                   # S key: False -> middle = Blue, index = Red
        self.blue = self.red = None         # last known fingertip positions (px)
        self.palm = None
        self.size = None                    # last known hand size (px)
        self.charge = 0.0                   # 0..1, the orbs grow with this
        self.blue_charge = 0.0              # 0..1, Blue's own grow-in: only while its finger is up
        self.blue_reach = None              # Blue's fingertip distance from the wrist (hand sizes)
        self.ratio = None                   # fingertip distance in hand sizes (None without a hand)
        self.converge = 0.0                 # 0..1 progress towards fusion
        self.spin = 0.0                     # orbit angle while converging
        self.fused_pos = None
        self.lost = 0.0                     # seconds with no hand while FUSED
        self.pinch = None                   # release-sign distance in hand sizes (None without a hand)
        self.pinch_time = 0.0               # how long the release sign has been held
        self.pinch_ready = False            # the sign was let go at least once since fusing
        self.pinch_armed = False            # a valid pinch is held: letting go fires
        self.fire_note = None               # why the release sign didn't fire this frame (debug log)
        self.shot_origin = self.shot_dir = self.shot_head = None   # shot_head: the orb's position while FIRE
        self.explode_pos, self.explode_radius = None, 0.0

    def _go(self, state):
        self.state, self.t_state = state, 0.0
        if state == IDLE:
            self.charge = self.blue_charge = 0.0   # orbs regrow from nothing after a cast

    def update(self, hand, dt, w, h, fire_pressed=False):
        """hand: tracking.Hand or None. Returns a list of event names."""
        events = []
        self.fire_note = None
        self.t_state += dt
        if hand is not None:
            self.blue, self.red = (hand.index, hand.middle) if self.swap else (hand.middle, hand.index)
            self.palm, self.size = hand.palm, hand.size
        self.ratio = hand.finger_ratio if hand is not None else None
        self.charge = min(1.0, max(0.0, self.charge + (dt if hand is not None else -dt) / C.CHARGE_TIME))
        self.blue_reach = hand.reach(self.blue) if hand is not None else None
        blue_up = self.blue_reach is not None and self.blue_reach >= C.BLUE_FINGER_UP
        self.blue_charge = min(self.charge, max(0.0, self.blue_charge + (dt if blue_up else -dt) / C.CHARGE_TIME))
        # The release sign: a held pose (not a motion), so it doesn't blur or get lost by the tracker.
        self.pinch = hand.pinch if hand is not None else None
        pinching = self.pinch is not None and self.pinch < C.PINCH_RATIO
        self.pinch_time = self.pinch_time + dt if pinching else 0.0
        s = self.state

        if fire_pressed and s not in (FIRE, COOLDOWN):
            self._fire(w, h)
            events.append("fire")
        elif s == IDLE:
            if hand is not None:
                self._go(CHARGING)
        elif s == CHARGING:
            if hand is not None and self.ratio < C.CONVERGE_RATIO and self.blue_charge > 0.5:   # no fuse without Blue
                self.converge, self.spin = 0.0, 0.0
                self._go(CONVERGING)
            elif hand is None and self.charge == 0:
                self._go(IDLE)
        elif s == CONVERGING:
            close = hand is not None and self.ratio < C.CONVERGE_RELEASE_RATIO
            self.converge += (dt if close else -2 * dt) / C.CONVERGE_TIME   # opening unwinds twice as fast
            self.spin += dt * (C.SPIN_START + (C.SPIN_END - C.SPIN_START) * min(self.converge, 1.0))
            if self.converge >= 1.0:
                self.fused_pos, self.lost, self.pinch_ready, self.pinch_armed = self.anchor(), 0.0, False, False
                self._go(FUSED)
                events.append("fuse")
            elif self.converge <= 0.0:
                self.converge = 0.0
                self._go(CHARGING)
        elif s == FUSED:
            if hand is not None and not pinching:
                self.pinch_ready = True     # the sign must START after fusing, not be carried over from the fuse
            # The pinch ARMS once the thumb has pinched both fingertips for PINCH_HOLD seconds (one-frame
            # glitches don't count); letting go FIRES. Losing the hand isn't letting go: it keeps the arm.
            if (pinching and self.pinch_ready and self.pinch_time >= C.PINCH_HOLD
                    and self.t_state > C.FUSE_ARM_TIME):
                self.pinch_armed = True
            # 1) Release check FIRST, so nothing below can end the fuse in the frame it fires.
            if self.pinch_armed and self.pinch is not None and self.pinch > C.PINCH_RELEASE_RATIO:
                self._fire(w, h)
                events.append("fire")
            else:
                # Why no fire? main.py prints this in debug mode.
                if pinching and not self.pinch_ready:
                    self.fire_note = "pinch was already held when Purple formed: open it, then pinch again"
                elif pinching and self.t_state <= C.FUSE_ARM_TIME:
                    self.fire_note = "too soon after fusing"
                elif self.pinch_armed and hand is not None:
                    self.fire_note = "armed: open the pinch to fire"
                elif hand is None and self.lost == 0.0:
                    self.fire_note = "hand lost"
                # 2) Opening the fingers does NOT cancel FUSED (you open them to make the sign).
                #    Only losing the hand or the timeout ends it.
                if hand is not None:
                    self.lost = 0.0
                    self.fused_pos = self.fused_pos + (self.anchor() - self.fused_pos) * min(1.0, dt * 12)
                else:
                    self.lost += dt
                if self.lost > C.FUSED_LOST_TIMEOUT or self.t_state > C.FUSED_TIMEOUT:
                    self._go(IDLE)
                    events.append("dissipate")
        elif s == FIRE:
            t = self.t_state
            k = 1 - (1 - min(t / C.LAUNCH_TIME, 1.0)) ** 2 if C.LAUNCH_TIME > 0 else 1.0   # ease-out flight
            self.shot_head = self.shot_origin + (self.explode_pos - self.shot_origin) * k
            boom = C.LAUNCH_TIME + C.IMPLODE_TIME + C.SILENCE_TIME
            if t - dt <= boom < t:   # crossed this frame (works even if a long frame skipped a phase)
                events.append("detonate")
            if t >= sum(_phase_times()):
                self._go(COOLDOWN)
                events.append("cooldown")
        elif s == COOLDOWN:
            if self.t_state >= C.COOLDOWN_TIME:
                self._go(IDLE)
        return events

    def phase(self):
        """(name, 0..1 progress) of the FIRE sequence, or (None, 0.0) outside FIRE."""
        if self.state != FIRE:
            return None, 0.0
        t = self.t_state
        for name, dur in zip(PHASES, _phase_times()):
            if t < dur:
                return name, t / dur
            t -= dur
        return PHASES[-1], 1.0

    def finger_dir(self):
        """Unit vector the fingers point along (palm -> fingertips), or None."""
        if self.blue is None:
            return None
        d = (self.blue + self.red) / 2 - self.palm
        n = _norm(d)
        return d / n if n > 0 else None

    def anchor(self):
        """Where Purple forms: the fingertips' midpoint, pushed FUSE_OFFSET hand sizes further along the
        fingers, so the orb floats just past the fingertips instead of on them."""
        mid = (self.blue + self.red) / 2
        d = self.finger_dir()
        return (mid if d is None else mid + d * (C.FUSE_OFFSET * self.size)).astype(np.float32)

    def _fire(self, w, h):
        """Launch the imaginary mass where the fingers point; with no hand, toward screen center or up."""
        diag = math.hypot(w, h)
        if self.state == FUSED:
            origin = self.fused_pos
        elif self.blue is not None and self.charge > 0:
            origin = self.anchor()
        else:
            origin = np.array([w / 2, h * 0.85])
        origin = np.asarray(origin, np.float32)
        d = self.finger_dir() if self.charge > 0 else None
        if d is None:
            d = np.array([w / 2, h / 2], np.float32) - origin
            if _norm(d) < 0.05 * diag:
                d = np.array([0.0, -1.0], np.float32)
        self.shot_dir = (d / _norm(d)).astype(np.float32)
        self.shot_origin, self.shot_head, self.fused_pos = origin, origin.copy(), origin.copy()
        size = self.size or C.DEFAULT_HAND_SIZE * diag
        # Explode EXPLODE_DISTANCE hand sizes along the shot (kept on screen). The sphere grows until it reaches
        # the farthest corner, so the crater swallows the whole frame.
        p = self.explode_pos = np.clip(origin + self.shot_dir * (C.EXPLODE_DISTANCE * size), 0, (w - 1, h - 1)).astype(np.float32)
        self.explode_radius = max(math.hypot(x - p[0], y - p[1]) for x in (0, w) for y in (0, h))
        self._go(FIRE)

    def render_positions(self):
        """Where to DRAW blue and red. While converging they orbit the anchor in a tightening spiral, sized
        to the hand (the real fingertips are too close together for a visible orbit)."""
        b, r = self.blue, self.red
        if self.state != CONVERGING or b is None:
            return b, r
        c = min(self.converge, 1.0)
        rad = C.SPIRAL_RADIUS * self.size * (1 - 0.8 * c)
        half = (b - r) / 2
        ang = math.atan2(half[1], half[0]) + self.spin
        off = np.array([math.cos(ang), math.sin(ang)], np.float32) * rad
        center = self.anchor()
        k = min(self.t_state / 0.15, 1.0)   # glide from the fingertips onto the spiral instead of jumping
        return b + (center + off - b) * k, r + (center - off - r) * k
