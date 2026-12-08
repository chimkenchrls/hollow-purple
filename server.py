"""Browser version: open http://localhost:8000

    python server.py                  # webcam
    python server.py --video a.mp4    # recorded clip
    python server.py --port 9000

Python still reads the camera and renders the effect (same code as main.py); the page just shows the
result as an MJPEG stream (a never-ending HTTP response of JPEG frames, which <img> plays natively)
full-window and sends your keypresses back (Space fire, S swap, D debug, R record). Listens on 127.0.0.1
only, so nothing is exposed to your network.
"""
import argparse
import queue
import threading

import cv2
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from main import Session, source_args

KEYS = {"fire": " ", "swap": "s", "debug": "d", "record": "r"}

PAGE = b"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hollow Purple</title>
<style>
  :root { color-scheme: dark; }
  html, body { margin: 0; height: 100%; overflow: hidden; background: #000; }
  /* cover: fill the whole window, cropping the edges instead of letterboxing */
  img { position: fixed; inset: 0; width: 100vw; height: 100vh; object-fit: cover; }
</style></head><body>
<img src="/stream" alt="Live webcam with Hollow Purple effects">
<script>
  const send = k => fetch("/key/" + k, { method: "POST", headers: { "X-Hollow": "1" } });
  const map = { " ": "fire", s: "swap", d: "debug", r: "record" };
  addEventListener("keydown", e => {
    const k = map[e.key.toLowerCase()];
    if (k && !e.repeat) { e.preventDefault(); send(k); }
  });
</script>
</body></html>"""


class Renderer:
    """Runs the effect loop on its own thread; every browser tab streams the latest JPEG."""

    def __init__(self, session):
        self.session = session
        self.keys = queue.SimpleQueue()
        self.cond = threading.Condition()
        self.jpeg = None
        self.running = True

    def run(self):
        while self.running:
            try:
                key = self.keys.get_nowait()
            except queue.Empty:
                key = None
            ok, buf = cv2.imencode(".jpg", self.session.step(key), [cv2.IMWRITE_JPEG_QUALITY, 85])
            with self.cond:
                self.jpeg = buf.tobytes()
                self.cond.notify_all()


def make_handler(renderer, port):
    allowed_hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass                                  # keep the terminal quiet

        def _trusted(self):
            # Host check blocks DNS-rebinding pages from reading the camera stream. The custom header on
            # key presses can't be sent cross-origin without a CORS preflight (which we never approve),
            # so other websites open in your browser can't fire or start recordings.
            if self.headers.get("Host") not in allowed_hosts:
                self.send_error(403)
                return False
            return True

        def do_GET(self):
            if not self._trusted():
                return
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(PAGE)))
                self.end_headers()
                self.wfile.write(PAGE)
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = None
                try:
                    while renderer.running:
                        with renderer.cond:
                            renderer.cond.wait_for(lambda: renderer.jpeg is not last, timeout=1.0)
                            jpeg = renderer.jpeg
                        if jpeg is None or jpeg is last:
                            continue
                        last = jpeg
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                         % len(jpeg) + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass                          # tab closed
            else:
                self.send_error(404)

        def do_POST(self):
            if not self._trusted():
                return
            name = self.path.removeprefix("/key/")
            if self.headers.get("X-Hollow") != "1" or name not in KEYS:
                self.send_error(400)
                return
            renderer.keys.put(KEYS[name])
            self.send_response(204)
            self.end_headers()

    return Handler


def main():
    ap = source_args(argparse.ArgumentParser(description="Hollow Purple in the browser"))
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    args.mouse = False                            # mouse mode needs the desktop window; use main.py --mouse

    renderer = Renderer(Session(args))
    worker = threading.Thread(target=renderer.run, daemon=True)
    worker.start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(renderer, args.port))
    server.daemon_threads = True
    print(f"Open http://localhost:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        renderer.running = False
        worker.join(timeout=2)                    # let the current frame finish before releasing the camera
        server.server_close()
        renderer.session.close()


if __name__ == "__main__":
    main()
