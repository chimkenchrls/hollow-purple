"""All the knobs. Tune here, not in the code.

Units (so behaviour is identical at any resolution and any distance from the camera):
  * HAND SIZE = wrist (landmark 0) to middle-finger knuckle (landmark 9), about 120-150 px at arm's length.
    Everything attached to the hand (orbs, particles, finger distances) is measured in it.
  * screen-scale effects (explosion, shockwave, shake, bloom) use fractions of the frame DIAGONAL
    (0.1 ~ 147 px at 1280x720) and diagonals per second
  * times                      : seconds
  * colors                     : (B, G, R) floats 0..1 -- OpenCV's channel order
"""


def _hex(code):
    """'#RRGGBB' -> (B, G, R) floats, because OpenCV stores pixels as BGR."""
    r, g, b = (int(code[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return (b, g, r)


# ---------------- Input ----------------
CAMERA_INDEX = None              # None = ask at startup when there's more than one camera
FRAME_W, FRAME_H = 1280, 720      # requested webcam resolution
TRACK_WIDTH = 640                 # frames are shrunk to this width for hand detection (much faster)

# ---------------- Hand model ----------------
MODEL_PATH = "models/hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MIN_DETECTION_CONF = 0.6
MIN_PRESENCE_CONF = 0.5
MIN_TRACKING_CONF = 0.5
# MediaPipe hand landmark indices
WRIST, MIDDLE_MCP = 0, 9          # hand size = distance between these
THUMB_TIP, INDEX_TIP, MIDDLE_TIP = 4, 8, 12   # Red on the index tip, Blue on the middle one (S swaps)
PALM = (0, 5, 9, 17)              # palm center = mean of wrist + index/middle/pinky knuckles (gives finger direction)

# ---------------- Hand -> orbs ----------------
HAND_RESET_GAP = 0.25             # hand gone longer than this -> smoothing restarts (orbs don't glide in from afar)
SIZE_SMOOTH = 0.3                 # 0..1 EMA weight for the hand-size estimate (lower = steadier)
DEFAULT_HAND_SIZE = 0.09          # diag. Used by --mouse and when firing with no hand seen yet

# One Euro filter (fingertip smoothing), see tracking.OneEuro
EURO_MIN_CUTOFF = 1.2             # Hz. Lower = steadier when still, but laggier
EURO_BETA = 4.0                   # how fast smoothing relaxes with speed. Higher = less lag on fast moves
EURO_D_CUTOFF = 1.0               # Hz, smoothing of the speed estimate the filter uses internally

# ---------------- State machine ----------------
CHARGE_TIME = 0.5                 # orb grow-in time
BLUE_FINGER_UP = 1.5              # Blue only appears while its fingertip is this many hand sizes from the wrist
                                  # (finger straight ~1.9, curled ~1.0). Debug shows the live value.
# Finger distance = |index tip - middle tip| / hand size. Measured on MediaPipe's sample photo: fingers held
# together ~0.31, loosely apart ~0.39; a clear V sign is ~0.6+. So: charge with a V, close it to fuse.
CONVERGE_RATIO = 0.33             # fingertips closer than this start CONVERGING
CONVERGE_RELEASE_RATIO = 0.42     # ...and must open past this to cancel (hysteresis: no flicker at the edge)
CONVERGE_TIME = 1.0               # seconds of holding the fingers together before fusing
SPIN_START, SPIN_END = 4.0, 18.0  # orbit speed (rad/s) at the start/end of converging
SPIRAL_RADIUS = 0.35              # hand sizes: orbit radius when converging starts (shrinks to 20% of this)
FUSE_OFFSET = 0.6                 # hand sizes: Purple sits this far past the fingertips, along the fingers
# Release sign: the thumb tip pinches BOTH the index and middle fingertips. Pinch distance = the farther of
# thumb->index and thumb->middle, in hand sizes. Measured on MediaPipe's sample photo: thumb resting ~0.64-0.78;
# a real three-finger pinch ~0.15-0.25.
PINCH_RATIO = 0.35                # pinch distance below this = pinched. THE main fire-sensitivity knob
PINCH_RELEASE_RATIO = 0.5         # ...and above this = let go, which FIRES (the gap stops jitter at the edge firing it)
PINCH_HOLD = 0.1                  # the pinch must be held this long to arm (rejects one-frame tracking glitches)
FUSE_ARM_TIME = 0.4               # after fusing, ignore the sign this long
FUSED_TIMEOUT = 6.0               # FUSED fizzles back to IDLE if not fired within this long
FUSED_LOST_TIMEOUT = 0.5          # FUSED orb dissipates if no hand is seen for this long
# FIRE runs these phases back to back, then COOLDOWN heals the crater, then IDLE.
LAUNCH_TIME = 0.25                # the orb shoots off along the fingers, trailing purple
IMPLODE_TIME = 0.2                # it collapses to a bright point and sucks nearby particles in
SILENCE_TIME = 0.15               # the held beat: particles freeze, the screen drops almost to black
DETONATE_TIME = 0.6               # flash, then the sphere expands until it erases the whole frame
CRATER_TIME = 0.3                 # the black crater sits there with its crackling rim
COOLDOWN_TIME = 0.8               # HEAL: the crater closes from its edges inward
EXPLODE_DISTANCE = 1.5            # hand sizes the orb travels before exploding (0 = right at the fingers)

# ---------------- Reaction image ----------------
REACTION_IMAGE = "assets/reaction.png"   # fills the screen behind the healing crater. None (or a missing file) = off
REACTION_TIME = 3.0               # seconds on screen, counted from the start of the heal
REACTION_FADE_IN, REACTION_FADE_OUT = 0.2, 0.4

# ---------------- Look ----------------
WHITE = (1.0, 1.0, 1.0)
BLUE = _hex("#3AA0FF")
RED = _hex("#FF2A2A")
CYAN = _hex("#5FF4FF")             # Blue's rim
BLUE_DEEP = _hex("#0A1A6A")        # Blue's dark core haze
CRIMSON = _hex("#5A0010")          # Red's outer edge
PURPLE = _hex("#A020F0")
PURPLE_DEEP = _hex("#6A00FF")
PINK_WHITE = _hex("#FFE0F6")       # Purple's hot core
FLASH_COLOR = _hex("#F2E0FF")      # white-violet detonation flash
ARC_COLOR = (1.0, 0.75, 0.9)      # violet-white lightning

# Keep BLUE_RADIUS + 1.18 * RED_RADIUS (max pulse) below CONVERGE_RATIO: then the two orbs can't overlap
# at any finger distance that hasn't started fusing yet (selftest checks this).
BLUE_RADIUS = 0.11                # hand sizes
RED_RADIUS = 0.16                 # hand sizes, ~1.5x Blue
RED_STRENGTH = 2.0                # Red vs Blue: multiplies Red's spray rate, spray speed and glow
RED_PULSE_HZ = 2.5
PURPLE_RADIUS = 0.5               # hand sizes
PURPLE_PULSE_HZ = 0.8             # slow, heavy
ARC_REFRESH = (2, 3)              # converging arcs regenerate every 2-3 frames
PURPLE_CRACKLE_RATE = 6.0         # surface lightning bolts per second on Purple
RED_RING_SPARKS = 36              # sparks thrown out by each heartbeat

# Camera-pixel warps (cv2.remap). Lens: >0 pinches inward, <0 bulges; reach is in orb radii.
BLUE_WARP, RED_WARP, WARP_REACH = 0.45, 0.3, 4.0
HAZE = 0.004                      # diag: heat-haze wobble around Purple
RING_WARP = 0.025                 # diag: how far the leading shockwave pushes pixels

# World fade: how much the camera is dimmed / desaturated (0..1)
FADE_DIM, FADE_DESAT = 0.5, 0.75  # fully converged and while FUSED
SILENCE_DIM = 0.96
FADE_RATE = 6.0                   # 1/s, how fast the fade follows its target

BLUE_EMIT_RATE = 220              # particles/s pulled into Blue (Red sprays RED_STRENGTH x this)
BLUE_PULL_SPEED = 1.2             # hand sizes/s infall speed
RED_SPRAY_SPEED = 1.6             # hand sizes/s base spray speed (x RED_STRENGTH)
AURA_EMIT_RATE = 220
AURA_OMEGA = 3.5                  # rad/s around Purple (on tilted ellipses)
AURA_SQUASH = 0.35                # ellipse height/width: how edge-on the orbits look
DEBRIS_COUNT = 700                # detonation debris + sparks
EMBER_RATE = 70                   # embers/s drifting off the crater rim
STREAK_TIME = 0.012               # s: fast particles draw a tail this long (motion streak)
MAX_PARTICLES = 4000

IMPLODE_SCALE = 0.1               # the orb collapses to this fraction of its size

FLASH_TIME = 0.2
DETONATE_FLASH_TIME = 0.35
SHOCK_TIME = 0.6
SHOCK_RADIUS = 0.45               # the fuse shockwave
SHOCK_RINGS = (0.75, 0.55, 0.38)  # detonation rings: max radius (diag) reached in SHOCK_TIME, so different speeds
SHAKE_CONVERGE = 0.003            # max screen-shake offsets (diag)
SHAKE_FUSE = 0.012
SHAKE_FIRE = 0.008                # launch
SHAKE_DETONATE = 0.04
SHAKE_DECAY = 4.0                 # 1/s
CHROMA_FIRE = 0.014               # detonation red/blue split: channel scale difference, decays like shake

EDGE_WIDTH = 0.006                # width of the crackling band around the void
DISTORT = 0.008                   # max pixel displacement near the void edge
CHROMA = 0.005                    # red/blue channel split near the void edge

BLOOM_DOWNSCALE = 4               # bloom is computed at 1/4 resolution (16x fewer pixels to blur)
BLOOM_SIGMAS = (0.004, 0.012, 0.03, 0.07)
BLOOM_WEIGHTS = (0.8, 0.6, 0.45, 0.3)
