# Hollow Purple – webcam VFX

Real-time hand-tracked energy effects with OpenCV and MediaPipe, using one hand (either one).

1. **Charge**: make a V with your index and middle fingers. **Blue** sits on the middle fingertip and only appears
   once that finger is straight up: a bright cyan orb that pulls particles and streaks in and pinches the camera
   image inward. **Red** sits on
   the index fingertip: a white-hot, crimson-edged orb with a heartbeat pulse. Each beat throws out a ring of
   sparks, and the orb bulges the image outward.
2. **Fuse**: press the two fingers together side by side and hold for about 1 s. The orbs spiral into
   each other with red/blue lightning between them while the camera feed darkens and loses its color.
   They become **Purple**, floating just past your fingertips. Purple has a white-pink core and a dark edge,
   an aura orbiting on tilted rings, surface lightning and heat haze.
3. **Fire**: bring your thumb in to pinch BOTH fingertips together, hold it a moment (that arms it), then
   let go: releasing the pinch fires. Holding it doesn't fire, and losing your hand while pinching doesn't
   fire either. Purple shoots
   off where your fingers point (`EXPLODE_DISTANCE` hand sizes), collapses to a point, and everything goes
   still and almost black for a beat. Then it detonates: a white-violet flash, an expanding sphere,
   shockwave rings, debris, color split and screen shake. Where the sphere reached, the feed is erased,
   erasing the whole feed: the screen goes black with a crackling purple rim around its edges. Then the crater
   heals as a circle closing in on the blast point, in under a second. It heals into the image in
   `REACTION_IMAGE` (`assets/reaction.png`), which fills the screen for 3 s and then fades back to the camera.
   Opening your fingers doesn't cancel the fuse. It fizzles out if you don't fire within 6 s, or if your
   hand leaves the frame for half a second.

The gestures follow descriptions of the technique from secondary sources:
- Blue (Lapse) attracts and Red (Reversal) repels.
- Colliding them creates an "imaginary mass" that erases what it hits.
- It is released with a pinch sign.
- One article gives the release sign as a thumb-and-index pinch with the middle finger extended. Here the
  middle finger joins the pinch.

All the visuals are procedural particles, glow and pixel warps. The one exception is the optional reaction
image (`REACTION_IMAGE` in `config.py`; set it to `None` to turn it off).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tracking.py                 # optional: downloads models/hand_landmarker.task (main.py also does this on first run)
```

Tested with Python 3.13, mediapipe 1.2.3, opencv-python 5.1, numpy 2.5. It uses the MediaPipe **Tasks** API
(`HandLandmarker`) because newer mediapipe releases removed `mp.solutions`.

## Run

```bash
python main.py                     # webcam: asks which camera if you have more than one
python main.py --camera 2          # skip the question (the list shows each camera's number)
python main.py --mouse             # no camera: mouse = hand, hold LEFT = press fingers, hold + let go RIGHT = pinch + fire
python main.py --video clip.mp4    # run on a recorded clip (loops)
python selftest.py                 # headless check: full state cycle, saves frames to test_output/
python selftest.py --video clip.mp4  # ...plus the real hand tracker on a clip
```

### In the browser

```bash
python server.py                   # then open http://localhost:8000
python server.py --video clip.mp4  # or run it on a clip; --port 9000 for another port
```

Python still reads the camera and draws the effects; the page shows the result and sends your keys
back. The video fills the whole window. It only listens on `127.0.0.1`, so nothing is exposed to your network.
Stop it with Ctrl+C. Mouse mode is desktop-only (`main.py --mouse`).

| Key | Action |
|---|---|
| SPACE | fire now (where your fingers point) |
| S | swap fingers (index = Blue, middle = Red) |
| D | debug overlay (landmarks, state, finger and pinch distances, FPS); the terminal also logs each state change and why a pinch didn't fire |
| R | start/stop recording to `recordings/*.mp4` |
| Q / ESC | quit |

## Files

- `main.py`: main loop, arguments, keys and recording
- `tracking.py`: the MediaPipe wrapper, One Euro smoothing, hand size, finger and pinch distances, and the mouse stand-in
- `state.py`: the IDLE → CHARGING → CONVERGING → FUSED → FIRE → COOLDOWN state machine
- `effects.py`: particles, orbs, camera warps, the explosion, erase mask, bloom and compositing (start with its top comment)
- `config.py`: every threshold, color and timing

## Tuning

Everything attached to the hand is measured in **hand sizes** (wrist to middle knuckle), so it works
near or far from the camera. Screen-wide effects (the explosion, shake, bloom) use fractions of the frame
diagonal. Turn on debug (`D`): it shows the live `fingers` and `pinch` values next to the thresholds they're
compared against.

- **Fuses too easily (e.g. with a relaxed hand), or won't fuse**: `CONVERGE_RATIO` and
  `CONVERGE_RELEASE_RATIO`. For reference, fingers held together read about 0.26–0.31 and loosely apart
  about 0.39; a clear V is 0.6+. `CONVERGE_TIME` is how long you must hold.
- **The pinch won't arm, or arms by accident**: `PINCH_RATIO`. Pinch and read `pinch`, then hold Purple with
  your thumb resting and read it again; set `PINCH_RATIO` between the two. `PINCH_HOLD` is how long the pinch
  must be held to arm (debug shows `ARMED`). Letting go fires once `pinch` rises above `PINCH_RELEASE_RATIO`. If the debug log says "pinch was already held when Purple formed", open the
  pinch and make it again: the sign has to start after the fuse.
- **Purple fizzles before you're ready**: `FUSED_TIMEOUT`, or `FUSED_LOST_TIMEOUT` if your hand briefly
  drops out of tracking.
- **The explosion**: `EXPLODE_DISTANCE` (hand sizes travelled; 0 = at your fingers). The sphere always grows to fill the frame.
  The phase timings are `LAUNCH_TIME`, `IMPLODE_TIME`, `SILENCE_TIME`, `DETONATE_TIME`, `CRATER_TIME`, and
  `COOLDOWN_TIME` for the heal. Shake, flash and color split: `SHAKE_DETONATE`, `DETONATE_FLASH_TIME`, `CHROMA_FIRE`.
- **Too much or too little warping / darkening**: `BLUE_WARP`, `RED_WARP`, `HAZE`, `RING_WARP`; `FADE_DIM`,
  `FADE_DESAT`, `SILENCE_DIM`.
- **Orbs too small or big**: `BLUE_RADIUS`, `RED_RADIUS`, `PURPLE_RADIUS`. Keep
  `BLUE_RADIUS + 1.18 × RED_RADIUS` below `CONVERGE_RATIO`, or the orbs overlap just before fusing.
- **Blue doesn't appear, or appears with the finger bent**: `BLUE_FINGER_UP`. Debug shows Blue's `reach`
  (fingertip to wrist in hand sizes): about 1.9 straight and 1.0 curled. You can't fuse until Blue is visible.
- **Orbs jitter or lag**: lower `EURO_MIN_CUTOFF` for steadier orbs, raise `EURO_BETA` for less lag.
- **Hand drops out**: `MIN_DETECTION_CONF` and `MIN_TRACKING_CONF`.

## Notes

- Hand tracking runs asynchronously (LIVE_STREAM mode), so landmarks are about one frame behind the image.
  That trade-off is what keeps it at 30+ FPS on a CPU.
- On Linux/Wayland you may see `Could not find the Qt platform plugin "wayland"`. It is harmless:
  OpenCV falls back to X11.
