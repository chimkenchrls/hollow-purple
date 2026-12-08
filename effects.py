"""Everything you see: particles, orbs, arcs, the explosion, shockwaves, the erase ("void") mask, and compositing.

THE CORE TRICK - read this first
  Effects are never drawn straight onto the camera image. Each frame they are painted onto a separate
  BLACK float32 "light layer" whose values may exceed 1.0 (extra-bright, HDR-style). Then:

      camera = warp(camera)                                 # lens pinch/bulge, heat haze, shockwave push
      camera = fade(camera)                                 # dim + desaturate: the world gives way to the energy
      bloom  = sum of GaussianBlur(layer) at a few radii    # light bleeding into its surroundings
      output = camera * (1 - void) + layer + bloom           # ADDITIVE: light can only brighten

  Adding light, instead of pasting colored pixels, is why this looks like glowing energy and not stickers:
  an orb over your hand lights up your hand, and a core brighter than 1.0 clips to pure white exactly like
  an overexposed lamp on a real camera. Blurring at several radii gives a tight halo plus a wide soft one,
  which reads as "intense light". The blur runs at 1/4 resolution (16x fewer pixels); blurred light has no
  fine detail anyway, so the upscale is invisible. The one thing that must be DARK (Purple's outer
  edge) is darkened after the bloom so glow can't fill it in.

FIRE (state.phase()): launch -> implode -> silence -> detonate -> crater, then COOLDOWN heals the crater.
"""
import math

import cv2
import numpy as np

import config as C
from state import CHARGING, CONVERGING, FIRE, FUSED, COOLDOWN

FREE, INFALL, AURA = 0, 1, 2           # particle behaviours
F32 = np.float32
rng = np.random.default_rng()


def ip(p):
    """Point -> int tuple for OpenCV drawing calls."""
    return int(round(float(p[0]))), int(round(float(p[1])))


def ease(x):
    """Smoothstep 0..1: starts and ends gently."""
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def scaled(color, k):
    return tuple(float(c) * k for c in color)


def _angles(n, away, spread):
    """n random directions (radians): all around, or within +-spread of the unit vector `away`."""
    if away is None:
        return rng.uniform(0, 2 * math.pi, n)
    return math.atan2(away[1], away[0]) + rng.uniform(-spread, spread, n)


def _dirs(ang):
    return np.stack([np.cos(ang), np.sin(ang)], 1).astype(F32)


def lerp_colors(a, b, k):
    """Per-particle mix of two colors. k: (n,) array 0..1 -> (n, 3)."""
    a, b = np.array(a, F32), np.array(b, F32)
    return a + (b - a) * k[:, None].astype(F32)


_SPRITES = {}
SPRITE_R = 48          # radius (px) the orb profiles are pre-rendered at


def _orb_sprite(color, core, edge):
    """Pre-render an orb profile once per look; glow_orb then only resizes and adds it."""
    key = (tuple(color), tuple(core), tuple(edge))
    if key not in _SPRITES:
        ext = int(SPRITE_R * 2.2)                          # exp(-1.2 * 2.2^2) ~ 0.3%: invisible beyond this
        xs = np.arange(-ext, ext + 1, dtype=F32)
        d2 = (xs[None, :] ** 2 + xs[:, None] ** 2) / F32(SPRITE_R ** 2)   # squared distance in orb radii
        body = np.exp(-1.2 * d2)                           # overall brightness falloff
        hot = np.exp(-d2 / 0.2)[..., None]                 # 1 at the center -> 0 by ~0.6 radii
        col, edge = np.array(color, F32), np.array(edge, F32)
        col = col + (edge - col) * np.clip(np.sqrt(d2) - 0.5, 0, 1)[..., None]   # body -> edge color at the rim
        _SPRITES[key] = (body[..., None] * (col + hot * (np.array(core, F32) - col))).astype(F32)
    return _SPRITES[key]


def glow_orb(layer, center, radius, color, gain=1.0, core=C.WHITE, edge=None):
    """Additively paint a soft orb: a `core`-colored hot center, a `color` body shifting to `edge` at the rim."""
    if radius < 1:
        return
    h, w = layer.shape[:2]
    half = int(radius * 2.2)
    size = 2 * half + 1
    spr = cv2.resize(_orb_sprite(color, core, edge or color), (size, size), interpolation=cv2.INTER_LINEAR)
    x0, y0 = int(round(float(center[0]))) - half, int(round(float(center[1]))) - half
    lx0, ly0, lx1, ly1 = max(x0, 0), max(y0, 0), min(x0 + size, w), min(y0 + size, h)   # clip to the frame
    if lx0 < lx1 and ly0 < ly1:
        layer[ly0:ly1, lx0:lx1] += spr[ly0 - y0:ly1 - y0, lx0 - x0:lx1 - x0] * F32(gain)


def bolt_walk(segs):
    """Random-walk offsets pinned to 0 at both ends: the shape of one lightning bolt."""
    walk = np.cumsum(rng.standard_normal(segs + 1)).astype(F32)
    return walk - np.linspace(walk[0], walk[-1], segs + 1, dtype=F32)


def lightning(layer, a, b, color, jitter=0.2, segs=14, thickness=2, walk=None):
    """A jagged electric arc from a to b, with a wide dim glow under a whiter core.
    walk: a bolt_walk to reuse, so a bolt can keep its shape for a few frames while its ends move."""
    a, b = np.asarray(a, F32), np.asarray(b, F32)
    v = b - a
    length = float(np.linalg.norm(v))
    if length < 2:
        return
    if walk is None:
        walk = bolt_walk(segs)
    segs = len(walk) - 1
    n = np.array([-v[1], v[0]], F32) / length                       # unit perpendicular
    t = np.linspace(0, 1, segs + 1, dtype=F32)[:, None]
    pts = [(a + v * t + n * (walk * jitter * length / math.sqrt(segs))[:, None]).astype(np.int32)]
    cv2.polylines(layer, pts, False, scaled(color, 0.3), thickness * 4, cv2.LINE_AA)
    whiter = tuple((c + max(color)) / 2 for c in color)
    cv2.polylines(layer, pts, False, whiter, thickness, cv2.LINE_AA)


def _orbit_offset(orb, scale):
    """Offsets of AURA particles on their tilted ellipses. orb columns: angle, radius (x scale), tilt, speed."""
    th, rr, tilt = orb[:, 0], orb[:, 1] * scale, orb[:, 2]
    lx, ly = np.cos(th) * rr, np.sin(th) * rr * C.AURA_SQUASH    # a circle seen at an angle is an ellipse
    ct, st = np.cos(tilt), np.sin(tilt)
    return np.stack([lx * ct - ly * st, lx * st + ly * ct], 1).astype(F32)


class Particles:
    """Structure-of-arrays particle system: one numpy array per attribute, updated all at once."""
    FIELDS = ("pos", "vel", "life", "max_life", "color", "big", "kind", "orb")

    def __init__(self, cap):
        self.cap = cap
        self.pos = np.zeros((0, 2), F32)
        self.vel = np.zeros((0, 2), F32)
        self.life = np.zeros(0, F32)
        self.max_life = np.zeros(0, F32)
        self.color = np.zeros((0, 3), F32)
        self.big = np.zeros(0, bool)
        self.kind = np.zeros(0, np.int8)
        self.orb = np.zeros((0, 4), F32)

    def __len__(self):
        return len(self.life)

    def emit(self, pos, vel, life, color, big=False, kind=FREE, orb=None):
        n = len(pos)
        if n == 0:
            return
        new = {"pos": pos, "vel": vel, "life": np.broadcast_to(life, (n,)), "max_life": np.broadcast_to(life, (n,)),
               "color": np.broadcast_to(color, (n, 3)), "big": np.broadcast_to(big, (n,)),
               "kind": np.broadcast_to(kind, (n,)), "orb": np.zeros((n, 4), F32) if orb is None else orb}
        for k, v in new.items():
            old = getattr(self, k)
            # Append, then keep only the newest `cap` particles (oldest are dropped when over the cap).
            setattr(self, k, np.concatenate([old, np.asarray(v, old.dtype)])[-self.cap:])

    def update(self, dt, attract=None, orbit=None):
        """attract = (center, core_radius, speed) for INFALL particles (Blue, the implosion);
        orbit = (center, radius) for AURA particles (Purple). None -> they drift free."""
        self.life -= dt
        alive = self.life > 0
        sel = self.kind == INFALL
        if sel.any():
            if attract is None:
                self.kind[sel] = FREE          # their orb is gone: let them drift away
            else:
                center, radius, speed = attract
                d = np.asarray(center, F32) - self.pos[sel]
                r = np.linalg.norm(d, axis=1, keepdims=True) + 1e-3
                nrm = d / r                                         # unit vector toward the center
                tan = np.stack([-nrm[:, 1], nrm[:, 0]], axis=1)     # unit vector around it
                # Gravity well: speed grows ~1/r^2 toward the core, capped so nothing overshoots it in a frame.
                spd = np.minimum(speed * np.clip((radius * 3 / r) ** 2, 1, 20), r * 0.8 / max(dt, 1e-3))
                target = (nrm + 0.6 * tan) * spd
                # Steer toward the target velocity instead of applying raw forces: stable at any frame rate.
                self.vel[sel] += (target - self.vel[sel]) * min(1.0, dt * 12)
                alive[sel] &= r[:, 0] > radius * 0.35            # swallowed by the core
        sel = self.kind == AURA
        if sel.any():
            if orbit is None:
                self.kind[sel] = FREE          # keep their last velocity: they fly off tangentially
            else:
                center, scale = orbit
                self.orb[sel, 0] += self.orb[sel, 3] * dt
                # Chase the point on the ellipse; storing it as velocity means released particles fly on.
                self.vel[sel] = (np.asarray(center, F32) + _orbit_offset(self.orb[sel], scale) - self.pos[sel]) * 12
        free = self.kind == FREE
        self.vel[free] *= math.exp(-1.5 * dt)                   # drag
        self.pos += self.vel * dt
        for k in self.FIELDS:
            setattr(self, k, getattr(self, k)[alive])

    def draw(self, layer, gain=1.0):
        """Splat particles as single pixels (plus-shapes for 'big' ones) with np.add.at: no Python loop.
        Fast ones also get a short tail along their velocity (motion streak). The bloom pass turns all of
        it into soft glowing sparks."""
        if not len(self):
            return
        h, w = layer.shape[:2]
        flat = layer.reshape(-1, 3)
        col = self.color * (self.life / self.max_life * gain)[:, None]     # fade out with age
        aura = self.kind == AURA
        col[aura] *= (0.3 + 0.35 * (1 + np.sin(self.orb[aura, 0])))[:, None]   # far side of the orbit dimmer: depth
        p = self.pos.astype(np.int32)

        def add(px, c):
            ok = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
            np.add.at(flat, px[ok, 1] * w + px[ok, 0], c[ok])

        add(p, col)
        if self.big.any():
            pb, cb = p[self.big], col[self.big] * 0.6
            for off in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                add(pb + off, cb)
        fast = (self.vel ** 2).sum(1) > (2 / C.STREAK_TIME) ** 2   # tails shorter than 2 px aren't worth it
        if fast.any():
            for k in (1, 2, 3):
                add((self.pos[fast] - self.vel[fast] * (C.STREAK_TIME * k / 3)).astype(np.int32),
                    col[fast] * (0.75 - 0.2 * k))


class Effects:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.diag = math.hypot(w, h)
        self.layer = np.zeros((h, w, 3), F32)
        self.parts = Particles(C.MAX_PARTICLES)
        self.void_mask = np.zeros((h, w), np.uint8)   # 255 where the explosion has erased the feed
        self.heal = None                                # 0..1 map: when each erased pixel heals (rim first)
        self.crater = None                              # (center, radius) of the last explosion
        self.flash, self.flash_time, self.flash_color = 0.0, C.FLASH_TIME, C.WHITE
        self.shake = 0.0
        self.ca, self.ca_center = 0.0, None             # chromatic aberration amount and its center
        self.dim = self.desat = 0.0                     # world fade, follows a per-state target
        self.rings = []                                 # shockwaves: [center, age, max radius (diag), warps?]
        self.warps = []                                 # this frame's camera warps: (kind, center, radius, amount)
        self.arc_walks, self.arc_timer = [], 0          # converging lightning, regenerated every few frames
        self.crackles = []                              # Purple's surface bolts: [angle a, angle b, life]
        self.last_beat = 0                              # Red's heartbeat counter
        self.reaction = self._load_reaction()           # the image the crater heals into (or None)
        self.reaction_t = None                          # seconds since it started
        self.time = 0.0
        self.grid_x, self.grid_y = np.meshgrid(np.arange(w, dtype=F32), np.arange(h, dtype=F32))

    def _load_reaction(self):
        """REACTION_IMAGE scaled once to cover the whole frame (center-cropped, no stretching), or None."""
        if not C.REACTION_IMAGE:
            return None
        img = cv2.imread(C.REACTION_IMAGE)
        if img is None:
            print(f"Reaction image not found: {C.REACTION_IMAGE} (set REACTION_IMAGE in config.py, or None)")
            return None
        k = max(self.w / img.shape[1], self.h / img.shape[0])
        img = cv2.resize(img, (max(self.w, round(img.shape[1] * k)), max(self.h, round(img.shape[0] * k))),
                         interpolation=cv2.INTER_AREA)
        y0, x0 = (img.shape[0] - self.h) // 2, (img.shape[1] - self.w) // 2
        return np.ascontiguousarray(img[y0:y0 + self.h, x0:x0 + self.w])

    def reaction_alpha(self):
        """0..1 opacity of the reaction image right now."""
        t = self.reaction_t
        if self.reaction is None or t is None or not 0 <= t < C.REACTION_TIME:
            return 0.0
        return min(1.0, t / max(C.REACTION_FADE_IN, 1e-6), (C.REACTION_TIME - t) / max(C.REACTION_FADE_OUT, 1e-6))

    # ------------------------------------------------------------------ per-frame entry point
    def render(self, frame, sm, events, dt):
        """frame: uint8 BGR camera image. sm: state.StateMachine. Returns the composited uint8 frame."""
        D = self.diag
        self.time += dt
        self.layer.fill(0)
        self.warps = []
        holes = []                                       # (center, radius, ring) to darken, applied last
        self._on_events(sm, events)

        attract = orbit = None
        fade, freeze = (0.0, 0.0), False
        s = sm.state
        phase, p = sm.phase()
        hs = sm.size or C.DEFAULT_HAND_SIZE * D          # hand size (px): orbs and their particles scale with it
        if s in (CHARGING, CONVERGING) and sm.blue is not None and sm.charge > 0:
            bpos, rpos = sm.render_positions()
            c = min(sm.converge, 1.0) if s == CONVERGING else 0.0
            # Each orb sprays/collects particles on the side facing AWAY from the other one, so the two
            # fingertip orbs (only ~half a hand apart) stay readable instead of smearing into one blob.
            d = bpos - rpos
            n = float(np.linalg.norm(d))
            away = d / n if n > 1 else None
            rb = self._blue(bpos, sm.blue_charge, dt, hs, away, 1 + c)
            attract = (bpos, rb, C.BLUE_PULL_SPEED * hs)
            self._red(rpos, sm.charge, dt, hs, None if away is None else -away, 1 + c)
            if s == CONVERGING:
                self._arcs(bpos, rpos, c)
                glow_orb(self.layer, sm.anchor(), C.PURPLE_RADIUS * hs * 0.7 * c, C.PURPLE, gain=1.5 * c)
                self.shake = max(self.shake, C.SHAKE_CONVERGE * D * c)
                fade = (C.FADE_DIM * c, C.FADE_DESAT * c)
        elif s == FUSED:
            r = self._purple(sm.fused_pos, dt, holes, C.PURPLE_RADIUS * hs)
            orbit = (sm.fused_pos, r)
            fade = (C.FADE_DIM, C.FADE_DESAT)
        elif s == FIRE:
            attract, orbit, fade, freeze = self._fire(sm, phase, p, dt, holes, hs)
        elif s == COOLDOWN and self.crater is not None:
            c, rad = self.crater
            self._embers(dt, c, rad * (1 - ease(sm.t_state / C.COOLDOWN_TIME)))

        if phase == "silence":
            self.dim, self.desat = fade                  # a cut, not a fade: the beat has to hit
        else:
            k = min(1.0, dt * C.FADE_RATE)
            self.dim += (fade[0] - self.dim) * k
            self.desat += (fade[1] - self.desat) * k
        if not freeze:
            self.parts.update(dt, attract, orbit)
        self.parts.draw(self.layer, 0.15 if freeze else 1.0)
        self._shockwaves(dt)
        return self._composite(frame, sm, holes, dt)

    # ------------------------------------------------------------------ one-shot events
    def _on_events(self, sm, events):
        D = self.diag
        if "fuse" in events:
            self._flash(1.0, C.FLASH_TIME, C.WHITE)
            self.shake = max(self.shake, C.SHAKE_FUSE * D)
            self.rings.append([sm.fused_pos.copy(), 0.0, C.SHOCK_RADIUS, False])
            self._burst(sm.fused_pos, 350, 1.2 * D)
        if "fire" in events:
            self._flash(0.3, C.FLASH_TIME, C.FLASH_COLOR)
            self.shake = max(self.shake, C.SHAKE_FIRE * D)
            self.void_mask.fill(0)
            self.heal = self.crater = None
            self._burst(sm.shot_origin, 120, 0.5 * D)
        if "detonate" in events:
            c = sm.explode_pos.copy()
            self._flash(1.0, C.DETONATE_FLASH_TIME, C.FLASH_COLOR)
            self.shake = max(self.shake, C.SHAKE_DETONATE * D)
            self.ca, self.ca_center = C.CHROMA_FIRE, c
            self.rings += [[c, 0.0, rad, i == 0] for i, rad in enumerate(C.SHOCK_RINGS)]   # the fastest warps pixels
            self.crater = (c, sm.explode_radius)
            if len(self.parts):                         # Red's push: everything frozen in the silence is blown out
                d = self.parts.pos - c
                d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-3
                self.parts.vel = d * rng.uniform(0.3, 1.0, (len(d), 1)).astype(F32) * F32(0.8 * D)
                self.parts.kind[:] = FREE
            self._burst(c, C.DEBRIS_COUNT, 1.6 * D, debris=True)
        if "cooldown" in events:
            self.reaction_t = 0.0                      # the crater heals into the reaction image
            # The crater is a circle around the blast: pixels heal in order of distance from its rim (0 at
            # the rim, 1 at the center), so it closes as a shrinking circle instead of just fading. (A distance
            # transform can't do this: the crater covers the whole frame, so there's no edge to measure from.)
            c, rad = self.crater
            r = np.sqrt((self.grid_x - F32(c[0])) ** 2 + (self.grid_y - F32(c[1])) ** 2)
            self.heal = 1 - r / F32(max(rad, 1.0))
            self.heal[self.void_mask == 0] = -1.0   # never-erased pixels stay visible
        if "dissipate" in events and sm.fused_pos is not None:
            self._burst(sm.fused_pos, 100, 0.3 * D)      # a small puff: the fuse fizzled

    def _flash(self, amount, seconds, color):
        if amount >= self.flash:
            self.flash, self.flash_time, self.flash_color = amount, seconds, color

    def _burst(self, pos, n, speed, debris=False):
        v = _dirs(rng.uniform(0, 2 * math.pi, n)) * rng.uniform(0.2, 1.0, (n, 1)).astype(F32) * F32(speed)
        col = lerp_colors(C.PURPLE, C.WHITE, rng.random(n) ** 2) * 1.8
        if debris:
            col[rng.random(n) < 0.3] = (0.9, 0.85, 0.95)     # pale chunks among the sparks
        self.parts.emit(np.repeat(np.asarray(pos, F32)[None], n, 0), v,
                        rng.uniform(0.4, 1.2 if debris else 1.0, n).astype(F32), col, big=rng.random(n) < 0.5)

    # ------------------------------------------------------------------ orbs
    def _blue(self, pos, charge, dt, hs, away, boost):
        """Convergence: a white-hot core -> cyan orb; particles spiral INTO it and the camera pinches inward."""
        r = C.BLUE_RADIUS * hs * ease(charge)
        glow_orb(self.layer, pos, r * 1.8, C.BLUE_DEEP, gain=0.9 * boost)
        glow_orb(self.layer, pos, r, C.CYAN, gain=1.4 * boost)
        self.warps.append(("lens", pos, r * C.WARP_REACH, C.BLUE_WARP * charge))
        n = rng.poisson(C.BLUE_EMIT_RATE * dt * charge)
        p = np.asarray(pos, F32) + _dirs(_angles(n, away, 2.0)) * (r * rng.uniform(2, 5, (n, 1))).astype(F32)
        col = lerp_colors(C.BLUE, C.CYAN, rng.random(n))
        col[rng.random(n) < 0.2] = C.WHITE
        self.parts.emit(p, np.zeros((n, 2), F32), rng.uniform(0.8, 1.4, n).astype(F32), col * 1.6,
                        big=rng.random(n) < 0.3, kind=INFALL)
        return max(r, 1.0)

    def _red(self, pos, charge, dt, hs, away, boost):
        """Divergence: a white-hot core -> red -> crimson orb with a heartbeat. Each beat throws a ring of
        sparks; it sprays RED_STRENGTH x Blue's rate and speed, and bulges the camera outward."""
        ph = (self.time * C.RED_PULSE_HZ) % 1.0
        beat = math.exp(-(min(ph, 1 - ph) / 0.07) ** 2) + 0.6 * math.exp(-((ph - 0.25) / 0.07) ** 2)   # lub-dub
        pulse = 1 + 0.18 * beat
        r = C.RED_RADIUS * hs * ease(charge) * pulse
        glow_orb(self.layer, pos, r, C.RED, gain=0.8 * C.RED_STRENGTH * pulse * boost, edge=C.CRIMSON)
        self.warps.append(("lens", pos, r * C.WARP_REACH, -C.RED_WARP * charge))
        beat_n = int(self.time * C.RED_PULSE_HZ)
        if beat_n != self.last_beat and charge > 0.5:
            n = C.RED_RING_SPARKS
            d = _dirs(np.linspace(0, 2 * math.pi, n, endpoint=False) + rng.uniform(-0.05, 0.05, n))
            speed = C.RED_SPRAY_SPEED * C.RED_STRENGTH * hs * 1.6
            self.parts.emit(np.asarray(pos, F32) + d * F32(r), d * F32(speed), rng.uniform(0.3, 0.45, n).astype(F32),
                            lerp_colors(C.RED, C.WHITE, rng.random(n) ** 2) * 2.0, big=True)
        self.last_beat = beat_n
        n = rng.poisson(C.BLUE_EMIT_RATE * C.RED_STRENGTH * dt * charge)
        d = _dirs(_angles(n, away, 1.8))
        speed = C.RED_SPRAY_SPEED * C.RED_STRENGTH * hs * rng.uniform(0.5, 1.2, (n, 1))
        col = lerp_colors(C.RED, C.WHITE, rng.random(n) ** 3) * 1.6
        self.parts.emit((np.asarray(pos, F32) + d * r * 0.5).astype(F32), (d * speed).astype(F32),
                        rng.uniform(0.3, 0.7, n).astype(F32), col, big=rng.random(n) < 0.3)

    def _arcs(self, b, r, c):
        """Red/blue lightning between the colliding orbs; each bolt keeps its shape for 2-3 frames."""
        n = 2 + int(3 * c)
        self.arc_timer -= 1
        if self.arc_timer <= 0 or len(self.arc_walks) != n:
            self.arc_walks = [bolt_walk(14) for _ in range(n)]
            self.arc_timer = int(rng.integers(C.ARC_REFRESH[0], C.ARC_REFRESH[1] + 1))
        for i, walk in enumerate(self.arc_walks):
            lightning(self.layer, b, r, scaled(C.RED if i % 2 else C.BLUE, 1 + 1.5 * c), jitter=0.25, walk=walk)

    def _purple(self, pos, dt, holes, radius, emit=True):
        """The imaginary mass: white-pink core, violet body, dark outer edge, surface lightning, heat haze,
        and an aura orbiting on tilted ellipses."""
        D = self.diag
        pulse = 1 + 0.08 * math.sin(self.time * C.PURPLE_PULSE_HZ * 2 * math.pi)
        r = radius * pulse
        glow_orb(self.layer, pos, r * 1.35, C.PURPLE_DEEP, gain=0.6)
        glow_orb(self.layer, pos, r, C.PURPLE, gain=1.3 * pulse, core=C.PINK_WHITE, edge=C.PURPLE_DEEP)
        holes.append((pos, r, 1.3))                     # a dark shell just outside the glow
        self.warps.append(("haze", pos, r * 2.2, C.HAZE * D))
        if rng.random() < C.PURPLE_CRACKLE_RATE * dt:
            a = rng.uniform(0, 2 * math.pi)
            self.crackles.append([a, a + rng.choice([-1, 1]) * rng.uniform(0.6, 1.8), rng.uniform(0.06, 0.14)])
        for cr in self.crackles:                        # chords across the face, re-jagged every frame
            a, b = (np.asarray(pos, F32) + _dirs(np.array([cr[0], cr[1]])) * F32(r * 0.85))
            lightning(self.layer, a, b, scaled(C.ARC_COLOR, 1.6), jitter=0.35, segs=8, thickness=1)
            cr[2] -= dt
        self.crackles = [cr for cr in self.crackles if cr[2] > 0]
        if emit:
            n = rng.poisson(C.AURA_EMIT_RATE * dt)
            plane = rng.integers(0, 3, n)               # three orbit planes, like a gyroscope
            orb = np.stack([rng.uniform(0, 2 * math.pi, n), rng.uniform(1.25, 2.0, n),
                            np.array([-0.7, 0.15, 1.0])[plane] + rng.normal(0, 0.08, n),
                            C.AURA_OMEGA * np.array([1.0, -0.8, 1.2])[plane] * rng.uniform(0.8, 1.2, n)], 1).astype(F32)
            pick = rng.random(n)
            col = lerp_colors(C.PURPLE, C.WHITE, rng.random(n) ** 2)
            col[pick > 0.75] = C.WHITE
            col[pick > 0.88] = C.RED                    # leftovers of the two orbs
            col[pick > 0.94] = C.BLUE
            self.parts.emit(np.asarray(pos, F32) + _orbit_offset(orb, r), np.zeros((n, 2), F32),
                            rng.uniform(0.8, 1.6, n).astype(F32), col * 1.8, big=rng.random(n) < 0.4,
                            kind=AURA, orb=orb)
        return r

    # ------------------------------------------------------------------ the explosion
    def _fire(self, sm, phase, p, dt, holes, hs):
        """Draw one frame of the FIRE sequence. Returns (attract, orbit, fade target, freeze particles)."""
        D = self.diag
        pos, r0 = sm.shot_head, C.PURPLE_RADIUS * hs
        point = r0 * C.IMPLODE_SCALE * 2
        if phase == "launch":
            r = self._purple(pos, dt, holes, r0)
            n = rng.poisson(900 * dt)                   # trail: sparks shed behind the flying orb
            v = -sm.shot_dir * rng.uniform(0.05, 0.3, (n, 1)) * D + rng.normal(0, 0.03 * D, (n, 2))
            self.parts.emit((pos + rng.normal(0, r0 * 0.3, (n, 2))).astype(F32), v.astype(F32),
                            rng.uniform(0.15, 0.4, n).astype(F32),
                            lerp_colors(C.PURPLE, C.PINK_WHITE, rng.random(n) ** 2) * 1.8, big=rng.random(n) < 0.5)
            return None, (pos, r), (C.FADE_DIM + 0.1, C.FADE_DESAT), False
        if phase == "implode":
            k = ease(p)
            r = r0 * (1 - (1 - C.IMPLODE_SCALE) * k)
            self._purple(pos, dt, holes, r, emit=False)
            glow_orb(self.layer, pos, point, C.PINK_WHITE, gain=1 + 3 * k)
            n = rng.poisson(600 * dt)                   # streaks pouring in, like Blue but stronger
            self.parts.emit((pos + _dirs(rng.uniform(0, 2 * math.pi, n)) * (r0 * rng.uniform(2, 5, (n, 1)))).astype(F32),
                            np.zeros((n, 2), F32), rng.uniform(0.3, 0.6, n).astype(F32),
                            lerp_colors(C.PURPLE, C.WHITE, rng.random(n)) * 1.8)
            self.parts.kind[:] = INFALL                  # everything still flying gets swallowed
            self.warps.append(("lens", pos, r0 * 4, 0.9 * k))
            self.shake = max(self.shake, 0.004 * D * k)
            return (pos, max(r, 1.0), C.BLUE_PULL_SPEED * hs * 4), None, ((C.FADE_DIM + C.SILENCE_DIM) / 2, 0.9), False
        if phase == "silence":
            glow_orb(self.layer, pos, point, C.PINK_WHITE, gain=4.0)
            self.shake = 0.0
            return None, None, (C.SILENCE_DIM, 1.0), True
        c, full = sm.explode_pos, sm.explode_radius
        if phase == "detonate":
            # The expanding sphere: everything it covers is erased; its light fades to leave the black crater.
            rad = max(int(full * (1 - (1 - p) ** 3)), 1)
            cv2.circle(self.void_mask, ip(c), rad, 255, -1)
            k = 1 - p
            cv2.circle(self.layer, ip(c), rad, scaled(C.PURPLE, 1.4 * k ** 1.5), -1, cv2.LINE_AA)
            cv2.circle(self.layer, ip(c), int(rad * 0.55), scaled(C.PINK_WHITE, 1.5 * k ** 2), -1, cv2.LINE_AA)
            cv2.circle(self.layer, ip(c), rad, scaled(C.FLASH_COLOR, 0.4 + 2 * k), max(2, int(0.02 * D * k)), cv2.LINE_AA)
            return None, None, (0.35, 0.6), False
        # Crater: the whole frame is void, so its rim is the screen edge: a flickering purple frame with bolts.
        w, h = self.w, self.h
        cv2.rectangle(self.layer, (0, 0), (w - 1, h - 1), scaled(C.PURPLE, 1.2 + 0.6 * rng.random()), max(2, int(0.012 * D)))
        for _ in range(3):
            a = (rng.uniform(0, w), rng.choice([0, h - 1])) if rng.random() < 0.5 else (rng.choice([0, w - 1]), rng.uniform(0, h))
            a = np.array(a, F32)
            lightning(self.layer, a, a + (np.array([w / 2, h / 2], F32) - a) * 0.08, scaled(C.ARC_COLOR, 1.5),
                      jitter=0.3, segs=6, thickness=1)
        self._embers(dt)
        return None, None, (0.25, 0.45), False

    def _embers(self, dt, c=None, rad=None):
        """Slow embers drifting off the crater rim, or anywhere in the void when there's no rim on screen."""
        n = rng.poisson(C.EMBER_RATE * dt)
        if n == 0 or (rad is not None and rad < 2):
            return
        u = _dirs(rng.uniform(0, 2 * math.pi, n))
        D = self.diag
        v = u * rng.uniform(0.003, 0.02, (n, 1)) * D + np.stack([np.zeros(n), -rng.uniform(0.005, 0.03, n) * D], 1)
        pos = (rng.random((n, 2)) * (self.w, self.h) if c is None
               else np.asarray(c, F32) + u * (rad * rng.uniform(0.97, 1.05, (n, 1))))
        self.parts.emit(pos.astype(F32), v.astype(F32),
                        rng.uniform(0.8, 1.8, n).astype(F32),
                        lerp_colors(C.PURPLE, C.PINK_WHITE, rng.random(n) ** 2) * 1.4, big=rng.random(n) < 0.3)

    def _shockwaves(self, dt):
        D = self.diag
        for ring in self.rings:
            ring[1] += dt
        self.rings = [rg for rg in self.rings if rg[1] < C.SHOCK_TIME]
        for c, age, rmax, warp in self.rings:
            k = age / C.SHOCK_TIME
            rad = max(int(ease(k ** 0.5) * rmax * D), 1)
            col = scaled(np.add(C.PURPLE, C.WHITE) / 2, 1.2 * (1 - k))
            cv2.circle(self.layer, ip(c), rad, col, max(1, int((1 - k) * 0.012 * D)), cv2.LINE_AA)
            if warp:
                self.warps.append(("ring", c, rad, C.RING_WARP * D * (1 - k)))

    # ------------------------------------------------------------------ camera warps
    def _apply_warps(self, img):
        """Bend the camera pixels in place with cv2.remap, each warp only inside its own box.
        lens: amount > 0 pinches inward (Blue, the implosion), < 0 bulges (Red). haze: wobble (Purple).
        ring: pushes pixels outward in a band at the given radius (the detonation shockwave)."""
        ring_w = 0.035 * self.diag
        for kind, c, R, amt in self.warps:
            reach = R + 3 * ring_w if kind == "ring" else R
            if reach < 2 or abs(amt) < 1e-3:
                continue
            cx, cy = float(c[0]), float(c[1])
            x0, x1 = max(int(cx - reach), 0), min(int(cx + reach) + 1, self.w)
            y0, y1 = max(int(cy - reach), 0), min(int(cy + reach) + 1, self.h)
            if x0 >= x1 or y0 >= y1:
                continue
            gx, gy = self.grid_x[y0:y1, x0:x1], self.grid_y[y0:y1, x0:x1]
            dx, dy = gx - F32(cx), gy - F32(cy)
            r = np.sqrt(dx * dx + dy * dy) + F32(1e-3)
            if kind == "lens":      # sample further out (content shrinks toward the center) or further in
                s = 1 + F32(amt) * np.clip(1 - r / F32(R), 0, 1) ** 2
                mx, my = F32(cx) + dx * s, F32(cy) + dy * s
            elif kind == "haze":
                f = np.clip(1 - r / F32(R), 0, 1) * F32(amt)
                mx = gx + f * np.sin(gy * F32(0.09) + F32(self.time * 11))
                my = gy + f * np.cos(gx * F32(0.09) + F32(self.time * 9))
            else:
                off = F32(amt) * np.exp(-((r - F32(R)) / F32(ring_w)) ** 2) / r
                mx, my = gx - dx * off, gy - dy * off
            img[y0:y1, x0:x1] = cv2.remap(img, mx.astype(F32), my.astype(F32), cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_REFLECT)

    # ------------------------------------------------------------------ void (erase) + composite
    def _void_roi(self):
        """Bounding box (y-slice, x-slice) of the erased region plus room for the edge effects, or None.
        All void work runs only inside it: usually a fraction of the frame instead of all of it."""
        x, y, bw, bh = cv2.boundingRect(self.void_mask)
        if bw == 0:
            return None
        m = int((4 * C.EDGE_WIDTH + C.DISTORT + C.CHROMA) * self.diag) + 4
        return slice(max(y - m, 0), min(y + bh + m, self.h)), slice(max(x - m, 0), min(x + bw + m, self.w))

    def _current_void(self, sm, roi):
        """0..1 float mask of the erased region inside roi, or None when nothing is erased."""
        if sm.state == FIRE:
            return cv2.GaussianBlur(self.void_mask[roi], (0, 0), 1.5).astype(F32) * F32(1 / 255)
        if sm.state == COOLDOWN and self.heal is not None:
            # Healing: a threshold p sweeps 0 -> 1 over the distance-to-edge map; pixels with heal < p
            # come back. SOFT is the width of the fade. p overshoots so the center (and the flicker) heal too.
            # Low-res noise on the threshold makes the closing edge flicker instead of sliding smoothly.
            soft = 12.0
            heal = self.heal[roi]
            h, w = heal.shape
            flick = cv2.resize(rng.random((h // 24 + 2, w // 24 + 2), dtype=F32), (w, h)) - F32(0.5)
            p = ease(sm.t_state / C.COOLDOWN_TIME) * (1 + 1 / soft + 0.05)
            return np.clip((heal - p + 0.08 * flick) * soft + 1, 0, 1)
        return None

    def _void_edges(self, frame, void, roi):
        """Glowing, crackling purple rim + displacement + chromatic aberration in a band around the void.
        frame, void: the roi crops. Returns the distorted uint8 crop; adds the rim light to self.layer."""
        D = self.diag
        h, w = void.shape
        s = C.BLOOM_DOWNSCALE
        sw, sh = max(w // s, 1), max(h // s, 1)
        small = cv2.resize(void, (sw, sh), interpolation=cv2.INTER_AREA)
        soft = cv2.GaussianBlur(small, (0, 0), max(C.EDGE_WIDTH * D / s, 0.5))
        band_s = np.clip(4 * soft * (1 - soft), 0, 1)   # 4x(1-x): 1 exactly on the edge, 0 deep inside/outside
        # All the work below runs only in the box around the band: when the void fills the frame, the rim is
        # off screen (no band at all) or a circle closing in, and the rest of the crop is untouched.
        by, bx = np.nonzero(band_s > 0.01)
        if not len(bx):
            return frame
        ly0, ly1, lx0, lx1 = by.min(), by.max() + 1, bx.min(), bx.max() + 1
        y0, y1, x0, x1 = ly0 * s, min(ly1 * s, h), lx0 * s, min(lx1 * s, w)
        band, size = band_s[ly0:ly1, lx0:lx1], (x1 - x0, y1 - y0)
        noise = rng.random((3, ly1 - ly0, lx1 - lx0), dtype=F32)   # fresh every frame -> the edge flickers/crackles

        # Displacement + chromatic aberration: each color channel is sampled from a slightly different,
        # noisy offset, only inside the band. Offsets are built at low res and upscaled once.
        amp, ca = C.DISTORT * D, C.CHROMA * D
        dx = cv2.resize(band * (noise[0] - 0.5) * (2 * amp), size)
        dy = cv2.resize(band * (noise[1] - 0.5) * (2 * amp), size)
        shift = cv2.resize(band * ca, size)
        # grid_x[r, c] == c, so this slice is the identity map for the box, in the crop's coordinates.
        mx, my = cv2.add(self.grid_x[y0:y1, x0:x1], dx), cv2.add(self.grid_y[y0:y1, x0:x1], dy)
        b, g, r = cv2.split(frame)
        b = cv2.remap(b, cv2.subtract(mx, shift), my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        g = cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        r = cv2.remap(r, cv2.add(mx, shift), my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        out = frame.copy()
        out[y0:y1, x0:x1] = cv2.merge([b, g, r])

        # Rim light: a steady purple glow on the edge, plus bright crackle where the noise is high.
        rim = (band * (0.4 + 1.8 * np.clip((noise[2] - 0.45) * 4, 0, 1)))[..., None] * np.array(C.PURPLE, F32)
        self.layer[roi][y0:y1, x0:x1] += cv2.resize(rim, size)
        # A few short lightning bolts sitting on the edge.
        ys, xs = np.nonzero(band_s > 0.6)
        for i in (rng.integers(0, len(xs), 4) if len(xs) else ()):
            a = np.array([roi[1].start + xs[i] * s, roi[0].start + ys[i] * s], F32)
            ang = rng.uniform(0, 2 * math.pi)
            tip = a + np.array([math.cos(ang), math.sin(ang)], F32) * 0.04 * D
            lightning(self.layer, a, tip, scaled(C.ARC_COLOR, 1.5), jitter=0.3, segs=6, thickness=1)
        return out

    def _bloom(self):
        """Blur the light layer at several radii and sum. Runs at 1/BLOOM_DOWNSCALE resolution; very wide
        radii are blurred on an even smaller copy (same look, far fewer pixels)."""
        s = C.BLOOM_DOWNSCALE
        sw, sh = self.w // s, self.h // s
        small = cv2.resize(self.layer, (sw, sh), interpolation=cv2.INTER_AREA)
        acc = np.zeros_like(small)
        for sigma, weight in zip(C.BLOOM_SIGMAS, C.BLOOM_WEIGHTS):
            sig, k = sigma * self.diag / s, 1
            while sig / k > 4:
                k *= 2
            src = small if k == 1 else cv2.resize(small, (sw // k, sh // k), interpolation=cv2.INTER_AREA)
            blurred = cv2.GaussianBlur(src, (0, 0), sig / k)
            acc += F32(weight) * (blurred if k == 1 else cv2.resize(blurred, (sw, sh)))
        return cv2.resize(acc, (self.w, self.h), interpolation=cv2.INTER_LINEAR)

    def _composite(self, frame, sm, holes, dt):
        # The camera stays uint8; light is float. cv2.add(..., dtype=CV_8U) adds them and saturates
        # (clips at 255) in one multithreaded pass, which is much faster than float math in numpy.
        base = frame.copy()                            # never modify the caller's frame
        self._apply_warps(base)
        if self.dim > 0.01 or self.desat > 0.01:       # the world fades out while the energy takes over
            gray = cv2.cvtColor(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            keep = 1 - self.dim
            base = cv2.addWeighted(base, (1 - self.desat) * keep, gray, self.desat * keep, 0)
        a = self.reaction_alpha()
        if a > 0:                                   # the image replaces the camera feed: the crater heals into it
            base = cv2.addWeighted(base, 1 - a, self.reaction, a, 0)
        roi = self._void_roi() if sm.state in (FIRE, COOLDOWN) else None
        void = self._current_void(sm, roi) if roi is not None else None
        if void is not None:
            crop = self._void_edges(base[roi], void, roi)
            # ERASE: camera * (1 - void) -> black wherever void = 1
            base[roi] = cv2.multiply(crop, cv2.cvtColor(1 - void, cv2.COLOR_GRAY2BGR), dtype=cv2.CV_8U)
        glow = cv2.addWeighted(self.layer, 255.0, self._bloom(), 255.0, 0.0)   # sharp light + soft light
        out = cv2.add(base, glow, dtype=cv2.CV_8U)
        if self.flash > 0:
            out = cv2.add(out, (*scaled(self.flash_color, 255.0 * self.flash), 0))
        for c, rad, ring in holes:                 # darken AFTER bloom so glow can't fill them
            self._darken(out, c, rad, ring)
        if self.ca > 2e-4:                          # red/blue split, radial around the explosion
            b, g, r = cv2.split(out)
            c = (float(self.ca_center[0]), float(self.ca_center[1]))

            def zoom(ch, s):
                return cv2.warpAffine(ch, cv2.getRotationMatrix2D(c, 0, s), (self.w, self.h),
                                      borderMode=cv2.BORDER_REFLECT)
            out = cv2.merge([zoom(b, 1 - self.ca), g, zoom(r, 1 + self.ca)])
        if self.shake > 0.5:
            dx, dy = rng.uniform(-1, 1, 2) * self.shake
            out = cv2.warpAffine(out, np.float32([[1, 0, dx], [0, 1, dy]]), (self.w, self.h),
                                 borderMode=cv2.BORDER_REFLECT)
        self.shake *= math.exp(-C.SHAKE_DECAY * dt)
        self.ca *= math.exp(-C.SHAKE_DECAY * dt)
        self.flash = max(0.0, self.flash - dt / self.flash_time)
        if self.reaction_t is not None:
            self.reaction_t += dt
            if self.reaction_t >= C.REACTION_TIME:
                self.reaction_t = None
        return out

    def _darken(self, img, center, radius, ring=0.0):
        """Darken a soft disc (ring=0), or a thin shell at `ring` radii (an orb's dark outer edge)."""
        h, w = img.shape[:2]
        cx, cy = float(center[0]), float(center[1])
        ext = radius * (ring + 0.6 if ring else 1.6)
        x0, x1 = max(int(cx - ext), 0), min(int(cx + ext) + 1, w)
        y0, y1 = max(int(cy - ext), 0), min(int(cy + ext) + 1, h)
        if x0 >= x1 or y0 >= y1 or radius < 1:
            return
        xs = (np.arange(x0, x1, dtype=F32) - cx)[None, :]
        ys = (np.arange(y0, y1, dtype=F32) - cy)[:, None]
        d2 = (xs * xs + ys * ys) / F32(radius * radius)
        a = 0.5 * np.exp(-((np.sqrt(d2) - ring) / 0.12) ** 2) if ring else 0.95 * np.exp(-d2 * d2)
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a)[..., None]
