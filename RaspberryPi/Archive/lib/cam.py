"""
cam.py - the camera helper for Pi Vision Camp.

It does the fiddly parts so your code can focus on ideas:
  * takes pictures from the USB camera
  * shows your pictures live in a web browser
  * lets your program read keys and mouse clicks from that browser page
  * draws shapes and text, finds faces, colors and hands

PICTURES ARE JUST NUMBERS
  A picture is a grid of pixels (a numpy array).
      img.shape        -> (height, width, 3)      e.g. (480, 640, 3)
      img[y, x]        -> one pixel: [red, green, blue], each 0-255
  y counts DOWN from the top, x counts RIGHT from the left.
  Colors are (red, green, blue), so (255, 0, 0) is red.
  (Plain OpenCV uses blue-green-red order. This module converts for you,
   so everything here is red-green-blue.)

Quick start:
    import cam
    photo = cam.snap()
    cam.save(photo, "hello.jpg")
"""

import atexit
import collections
import contextlib
import gc
import glob
import os
import re
import socket
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Settings (instructors can override these with environment variables)
# --------------------------------------------------------------------------
WIDTH = int(os.environ.get("CAM_WIDTH", 640))
HEIGHT = int(os.environ.get("CAM_HEIGHT", 480))
FPS = int(os.environ.get("CAM_FPS", 30))
MIRROR = os.environ.get("CAM_MIRROR", "1") != "0"   # selfie-style, like a mirror
PORT = int(os.environ.get("CAM_PORT", 8000))
FAKE = os.environ.get("CAM_FAKE", "0") == "1"        # pretend camera, for testing
PHOTO_FOLDER = "photos"
WARMUP_FRAMES = 10   # USB cameras start dark; skip the first few pictures

# --------------------------------------------------------------------------
# Colors (red, green, blue)
# --------------------------------------------------------------------------
RED = (255, 0, 0)
GREEN = (0, 200, 0)
BLUE = (0, 90, 255)
YELLOW = (255, 230, 0)
ORANGE = (255, 140, 0)
PURPLE = (150, 60, 220)
PINK = (255, 80, 180)
CYAN = (0, 220, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (128, 128, 128)

# Hand point numbers for find_hands(). Each hand has 21 points.
WRIST = 0
THUMB_TIP = 4
INDEX_KNUCKLE, INDEX_TIP = 6, 8
MIDDLE_KNUCKLE, MIDDLE_TIP = 10, 12
RING_KNUCKLE, RING_TIP = 14, 16
PINKY_KNUCKLE, PINKY_TIP = 18, 20


class CameraError(Exception):
    """Something went wrong with the camera, explained in plain words."""


# Ctrl+C should just stop the program, not print a scary error.
_original_excepthook = sys.excepthook


def _friendly_excepthook(kind, value, traceback):
    if issubclass(kind, KeyboardInterrupt):
        print("\nStopped.")
        return
    if issubclass(kind, CameraError):
        print(f"\nCamera problem: {value}")
        return
    _original_excepthook(kind, value, traceback)


sys.excepthook = _friendly_excepthook


# ==========================================================================
# The camera
# ==========================================================================
_SKIP_DEVICE_NAMES = ("pispbe", "hevc", "rp1-cfe", "bcm2835")


def _video_devices():
    """USB camera devices, skipping the Pi's own built-in video hardware."""
    def number(path):
        digits = re.sub(r"\D", "", path)
        return int(digits) if digits else 0

    found = []
    for path in sorted(glob.glob("/dev/video*"), key=number):
        name_file = f"/sys/class/video4linux/{os.path.basename(path)}/name"
        try:
            with open(name_file) as f:
                name = f.read().strip()
        except OSError:
            name = ""
        if any(skip in name.lower() for skip in _SKIP_DEVICE_NAMES):
            continue
        found.append((path, name))
    return found


class _FakeCapture:
    """A pretend camera: a moving orange ball on a gradient. For testing."""

    def __init__(self):
        self.start = time.time()
        y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
        bg = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        bg[..., 0] = (x * 120 // WIDTH + 40).astype(np.uint8)    # blue (BGR)
        bg[..., 1] = (y * 120 // HEIGHT + 40).astype(np.uint8)   # green
        bg[..., 2] = 60                                          # red
        self.background = bg
        self.last = 0.0

    def read(self):
        wait = self.last + 1 / FPS - time.time()
        if wait > 0:
            time.sleep(wait)
        self.last = time.time()
        t = self.last - self.start
        frame = self.background.copy()
        bx = int(WIDTH / 2 + WIDTH / 3 * np.cos(t * 1.3))
        by = int(HEIGHT / 2 + HEIGHT / 3 * np.sin(t * 1.7))
        cv2.circle(frame, (bx, by), 30, (0, 140, 255), -1)        # orange (BGR)
        cv2.putText(frame, "FAKE CAMERA", (10, HEIGHT - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return True, frame

    def release(self):
        pass


class _Camera:
    def __init__(self):
        self.cond = threading.Condition()
        self.frame = None
        self.frame_id = 0
        self.error = None
        self.cap = None
        self.device = None
        self._open()
        threading.Thread(target=self._loop, daemon=True, name="camera").start()

    def _open(self):
        if FAKE:
            self.cap, self.device = _FakeCapture(), "fake camera"
            return
        wanted = os.environ.get("CAM_DEVICE")
        candidates = [(wanted, "")] if wanted else _video_devices()
        for path, name in candidates:
            cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, FPS)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, test = cap.read()
            if ok and test is not None:
                self.cap = cap
                self.device = f"{path} {name}".strip()
                return
            cap.release()
        raise CameraError(
            "I couldn't find a working camera.\n"
            "  * Is the USB camera plugged in? Try unplugging it and plugging it back in.\n"
            "  * Is another program already using it? Stop it with Ctrl+C in its terminal.\n"
            "  * Still stuck? Run:  v4l2-ctl --list-devices")

    def _loop(self):
        failures = 0
        while True:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                failures += 1
                if failures > 30:
                    with self.cond:
                        self.error = "The camera stopped sending pictures. Is the cable loose?"
                        self.cond.notify_all()
                    time.sleep(1)
                    try:
                        self.cap.release()
                        self._open()
                        failures = 0
                        with self.cond:
                            self.error = None
                    except CameraError:
                        pass
                else:
                    time.sleep(0.03)
                continue
            failures = 0
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if MIRROR:
                frame = cv2.flip(frame, 1)
            with self.cond:
                self.frame = frame
                self.frame_id += 1
                self.cond.notify_all()

    def release(self):
        if self.cap is not None:
            self.cap.release()


_camera_lock = threading.Lock()
_camera_obj = None
_thread_state = threading.local()


def _camera():
    global _camera_obj
    with _camera_lock:
        if _camera_obj is None:
            _camera_obj = _Camera()
            atexit.register(_camera_obj.release)
        return _camera_obj


def get_frame():
    """Get the newest picture from the camera.

    In a loop, this waits for the *next* new picture, so your loop runs
    at the camera's speed (about 30 times a second)."""
    cam = _camera()
    last = getattr(_thread_state, "last_frame_id", 0)
    deadline = time.time() + 5
    with cam.cond:
        while cam.frame_id <= last or cam.frame_id < WARMUP_FRAMES:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise CameraError(cam.error or "No pictures from the camera for 5 seconds.")
            cam.cond.wait(remaining)
        _thread_state.last_frame_id = cam.frame_id
        return cam.frame.copy()


def snap():
    """Take a photo. Returns the picture."""
    return get_frame()


def camera_name():
    """Which camera device is being used (handy for troubleshooting)."""
    return _camera().device


# ==========================================================================
# The live view (a web page that shows your pictures)
# ==========================================================================
_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Live view - HOSTNAME</title>
<style>
 body { background:#15171c; color:#e8e8e8; font-family:system-ui,sans-serif;
        margin:0; display:flex; flex-direction:column; align-items:center; }
 h1 { font-size:18px; font-weight:600; margin:14px 0 8px; }
 #v { max-width:96vw; max-height:80vh; border-radius:8px; cursor:crosshair;
      background:#000; min-width:320px; min-height:240px; }
 #info { margin:10px; font-size:14px; color:#9aa0aa; }
 b { color:#fff; }
</style></head>
<body>
<h1>Live view &mdash; HOSTNAME</h1>
<img id="v" alt="Waiting for your program to show a picture...">
<div id="info">Click the picture, then press keys: your program can read them.
 Last key: <b id="k">&ndash;</b> &nbsp; Last click: <b id="c">&ndash;</b>
 &nbsp; <span id="s"></span></div>
<script>
const img = document.getElementById('v');
function connect() { img.src = '/stream?t=' + Date.now(); }
img.onerror = () => setTimeout(connect, 1000);
connect();
// If the program restarts, reconnect by itself.
let down = false;
setInterval(() => {
  fetch('/ping', {cache: 'no-store'})
    .then(() => { if (down) { down = false; connect(); }
                  document.getElementById('s').textContent = ''; })
    .catch(() => { down = true;
                   document.getElementById('s').textContent = '(program not running)'; });
}, 1500);
const names = {' ': 'space', 'ArrowLeft': 'left', 'ArrowRight': 'right',
               'ArrowUp': 'up', 'ArrowDown': 'down', 'Enter': 'enter',
               'Escape': 'escape', 'Backspace': 'backspace'};
document.addEventListener('keydown', e => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  let k = names[e.key] || (e.key.length === 1 ? e.key.toLowerCase() : null);
  if (!k) return;
  e.preventDefault();
  document.getElementById('k').textContent = k;
  fetch('/key?k=' + encodeURIComponent(k)).catch(() => {});
});
img.addEventListener('click', e => {
  if (!img.naturalWidth) return;
  const x = Math.round(e.offsetX * img.naturalWidth / img.clientWidth);
  const y = Math.round(e.offsetY * img.naturalHeight / img.clientHeight);
  document.getElementById('c').textContent = x + ', ' + y;
  fetch('/click?x=' + x + '&y=' + y).catch(() => {});
});
</script></body></html>
"""


class _Live:
    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg = None
        self.jpeg_id = 0
        self.keys = collections.deque(maxlen=50)
        self.clicks = collections.deque(maxlen=50)
        try:
            self.server = ThreadingHTTPServer(("0.0.0.0", PORT), _Handler)
        except OSError:
            raise CameraError(
                f"The live view (port {PORT}) is already in use.\n"
                "  Another of your programs is probably still running.\n"
                "  Find its terminal, press Ctrl+C, then try again.")
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True,
                         name="live-view").start()
        host = socket.gethostname()
        print(f"Live view: open  http://{host}.local:{PORT}  in your browser")


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):   # keep the terminal quiet
        pass

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        live = _live_obj
        if url.path == "/":
            page = _PAGE.replace("HOSTNAME", socket.gethostname()).encode()
            self._reply(200, page, "text/html; charset=utf-8")
        elif url.path == "/stream":
            self._stream(live)
        elif url.path == "/key":
            key_name = query.get("k", [""])[0][:20]
            if key_name:
                live.keys.append(key_name)
            self._reply(204)
        elif url.path == "/click":
            try:
                live.clicks.append((int(query["x"][0]), int(query["y"][0])))
            except (KeyError, ValueError):
                pass
            self._reply(204)
        elif url.path == "/ping":
            self._reply(200, b"ok", "text/plain")
        else:
            self._reply(404, b"not found", "text/plain")

    def _reply(self, code, body=b"", content_type=None):
        self.send_response(code)
        if content_type:
            self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _stream(self, live):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = -1
        try:
            while True:
                with live.cond:
                    live.cond.wait_for(lambda: live.jpeg_id != last, timeout=5)
                    jpeg, last = live.jpeg, live.jpeg_id
                if jpeg is None:
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                 b"Content-Length: " + str(len(jpeg)).encode()
                                 + b"\r\n\r\n" + jpeg + b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


_live_lock = threading.Lock()
_live_obj = None


def _live():
    global _live_obj
    with _live_lock:
        if _live_obj is None:
            _live_obj = _Live()
        return _live_obj


def _to_rgb_uint8(img):
    """Turn masks, gray pictures and number grids into a normal color picture."""
    img = np.asarray(img)
    if img.dtype == bool:
        img = img.astype(np.uint8) * 255
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    return np.ascontiguousarray(img)


def show(img):
    """Show a picture in the live view web page."""
    live = _live()
    img = _to_rgb_uint8(img)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 80])
    if ok:
        with live.cond:
            live.jpeg = buf.tobytes()
            live.jpeg_id += 1
            live.cond.notify_all()


def live(process=None):
    """Run forever: get a picture, give it to your function, show the result.

        def my_filter(frame):
            return 255 - frame
        cam.live(my_filter)

    If your function returns nothing, the (drawn-on) frame is shown."""
    while True:
        frame = get_frame()
        result = process(frame) if process else frame
        show(frame if result is None else result)


_preview_on = False
_preview_thread = None


def preview(on=True):
    """Keep showing the camera in the live view, in the background.
    Handy while your program waits for you to type in the terminal."""
    global _preview_on, _preview_thread
    _preview_on = on
    _live()
    if on and _preview_thread is None:
        def run():
            while True:
                if _preview_on:
                    show(get_frame())
                else:
                    time.sleep(0.05)
        _preview_thread = threading.Thread(target=run, daemon=True, name="preview")
        _preview_thread.start()


def key():
    """The next key pressed on the live view page, or None if there isn't one.
    Letters come as "a", "b"...; also "space", "enter", "left", "right", "up", "down"."""
    keys = _live().keys
    return keys.popleft() if keys else None


def wait_for_key():
    """Wait until a key is pressed on the live view page, then return it."""
    while True:
        k = key()
        if k is not None:
            return k
        time.sleep(0.02)


def click():
    """Where the picture in the live view was last clicked, as (x, y), or None."""
    clicks = _live().clicks
    return clicks.popleft() if clicks else None


# ==========================================================================
# Drawing (all colors are (red, green, blue))
# ==========================================================================
def text(img, words, x, y, color=WHITE, size=1.0):
    """Write words on a picture. (x, y) is the top-left corner of the text."""
    words = str(words)
    thickness = max(1, int(round(2 * size)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    (_, h), _ = cv2.getTextSize(words, font, size, thickness)
    spot = (int(x), int(y) + h)
    cv2.putText(img, words, spot, font, size, BLACK, thickness + 2, cv2.LINE_AA)
    cv2.putText(img, words, spot, font, size, tuple(map(int, color)), thickness, cv2.LINE_AA)


def circle(img, x, y, radius, color=RED, fill=True, line_width=3):
    """Draw a circle centered at (x, y)."""
    cv2.circle(img, (int(x), int(y)), max(1, int(radius)), tuple(map(int, color)),
               -1 if fill else int(line_width), cv2.LINE_AA)


def rectangle(img, x1, y1, x2, y2, color=GREEN, fill=False, line_width=3):
    """Draw a rectangle from corner (x1, y1) to corner (x2, y2)."""
    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), tuple(map(int, color)),
                  -1 if fill else int(line_width), cv2.LINE_AA)


def line(img, x1, y1, x2, y2, color=YELLOW, line_width=3):
    """Draw a line from (x1, y1) to (x2, y2)."""
    cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), tuple(map(int, color)),
             max(1, int(line_width)), cv2.LINE_AA)


def triangle(img, x1, y1, x2, y2, x3, y3, color=YELLOW, fill=True, line_width=3):
    """Draw a triangle with corners (x1, y1), (x2, y2) and (x3, y3)."""
    points = np.array([[x1, y1], [x2, y2], [x3, y3]], dtype=np.int32)
    if fill:
        cv2.fillPoly(img, [points], tuple(map(int, color)), cv2.LINE_AA)
    else:
        cv2.polylines(img, [points], True, tuple(map(int, color)), int(line_width), cv2.LINE_AA)


def ellipse(img, x, y, width, height, color=WHITE, fill=True, line_width=3):
    """Draw an oval centered at (x, y)."""
    cv2.ellipse(img, (int(x), int(y)), (max(1, int(width / 2)), max(1, int(height / 2))),
                0, 0, 360, tuple(map(int, color)), -1 if fill else int(line_width), cv2.LINE_AA)


# ==========================================================================
# Changing pictures
# ==========================================================================
def shrink(img, width):
    """Make a smaller copy of a picture, `width` pixels wide (keeps its shape)."""
    h, w = img.shape[:2]
    height = max(1, round(h * width / w))
    return cv2.resize(img, (int(width), int(height)), interpolation=cv2.INTER_AREA)


def resize(img, width, height, smooth=True):
    """Stretch or squash a picture to exactly width x height.
    smooth=False keeps hard-edged blocky pixels (good for pixel art)."""
    how = cv2.INTER_AREA if smooth else cv2.INTER_NEAREST
    return cv2.resize(img, (int(width), int(height)), interpolation=how)


def to_gray(img):
    """Black-and-white version: one brightness number (0-255) per pixel."""
    return cv2.cvtColor(_to_rgb_uint8(img), cv2.COLOR_RGB2GRAY)


def blur(img, amount=5):
    """Blur a picture. Bigger amount = blurrier."""
    size = max(1, int(amount)) * 2 + 1
    return cv2.GaussianBlur(img, (size, size), 0)


# ==========================================================================
# Saving and loading
# ==========================================================================
def _script_folder():
    script = sys.argv[0] if sys.argv and sys.argv[0] else ""
    return os.path.dirname(os.path.abspath(script)) if script else os.getcwd()


def save(img, name=None):
    """Save a picture into the photos folder next to your program.
    Returns the file's path."""
    folder = os.path.join(_script_folder(), PHOTO_FOLDER)
    os.makedirs(folder, exist_ok=True)
    if not name:
        name = datetime.now().strftime("photo_%H-%M-%S-%f")[:-3] + ".jpg"
    if not os.path.splitext(name)[1]:
        name += ".jpg"
    path = os.path.join(folder, name)
    cv2.imwrite(path, cv2.cvtColor(_to_rgb_uint8(img), cv2.COLOR_RGB2BGR))
    print(f"Saved {PHOTO_FOLDER}/{name}")
    return path


def load(name):
    """Load a picture from a file (looks in the photos folder too)."""
    for path in (name, os.path.join(_script_folder(), PHOTO_FOLDER, name)):
        if os.path.exists(path):
            img = cv2.imread(path)
            if img is not None:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    raise FileNotFoundError(f"Couldn't find a picture called {name}")


def make_gif(pictures, name="movie.gif", fps=5):
    """Turn a list of pictures into an animated GIF in the photos folder."""
    from PIL import Image
    if not pictures:
        raise ValueError("make_gif needs at least one picture")
    frames = [Image.fromarray(shrink(_to_rgb_uint8(p), 480)) for p in pictures]
    folder = os.path.join(_script_folder(), PHOTO_FOLDER)
    os.makedirs(folder, exist_ok=True)
    if not name.lower().endswith(".gif"):
        name += ".gif"
    path = os.path.join(folder, name)
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0)
    print(f"Saved {PHOTO_FOLDER}/{name} ({len(frames)} frames)")
    return path


# ==========================================================================
# Colors
# ==========================================================================
def hsv(img):
    """Convert to hue-saturation-brightness.
    Hue is the color, from 0 to 180 around the color wheel:
        red 0 (and 180), orange 15, yellow 30, green 60, cyan 90, blue 120, purple 150
    Saturation (0-255): how strong the color is.  Brightness (0-255): how light."""
    return cv2.cvtColor(img, cv2.COLOR_RGB2HSV)


def color_at(img, x, y):
    """The (hue, saturation, brightness) around pixel (x, y)."""
    h, w = img.shape[:2]
    x, y = int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))
    patch = hsv(img[max(0, y - 3):y + 4, max(0, x - 3):x + 4])
    hue, sat, val = np.median(patch.reshape(-1, 3), axis=0)
    return int(hue), int(sat), int(val)


def color_mask(img, hue, hue_range=10, min_saturation=100, min_brightness=60):
    """True wherever the picture is close to the given hue, False elsewhere."""
    hsv_img = hsv(img)
    hues = hsv_img[:, :, 0].astype(np.int16)
    distance = np.abs(hues - int(hue))
    distance = np.minimum(distance, 180 - distance)   # the color wheel wraps around
    return ((distance <= hue_range)
            & (hsv_img[:, :, 1] >= min_saturation)
            & (hsv_img[:, :, 2] >= min_brightness))


def find_color(img, hue, hue_range=10, min_saturation=100, min_brightness=60, min_pixels=200):
    """Find a colored object. Returns (x, y, size) of its middle, or None."""
    mask = color_mask(img, hue, hue_range, min_saturation, min_brightness).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    size = int(stats[biggest, cv2.CC_STAT_AREA])
    if size < min_pixels:
        return None
    x, y = centers[biggest]
    return int(x), int(y), size


# ==========================================================================
# Faces
# ==========================================================================
_face_finder = None
face_finder_name = None   # which face finder is in use (for troubleshooting)
FACE_SEARCH_WIDTH = 320


def _make_face_finder():
    """Prefer the YuNet face finder (a small neural network); fall back to the
    older Haar cascade that ships with OpenCV 4."""
    global face_finder_name
    try:
        path = _model_path("face_detection_yunet_2023mar.onnx")
        finder = cv2.FaceDetectorYN.create(path, "", (WIDTH, HEIGHT), 0.7, 0.3, 50)
        face_finder_name = "yunet"
        return finder
    except Exception:
        pass
    folders = [getattr(getattr(cv2, "data", None), "haarcascades", ""),
               "/usr/share/opencv4/haarcascades/", "/usr/share/opencv/haarcascades/"]
    for folder in folders:
        path = os.path.join(folder, "haarcascade_frontalface_default.xml")
        if folder and os.path.exists(path):
            face_finder_name = "haar"
            return cv2.CascadeClassifier(path)
    raise CameraError("The face finder files are missing. Run the setup script again.")


def find_faces(img):
    """Find faces. Returns a list of (x, y, width, height) boxes, biggest first."""
    global _face_finder
    if _face_finder is None:
        _face_finder = _make_face_finder()
    img = _to_rgb_uint8(img)
    h, w = img.shape[:2]
    # Look for faces in a half-size copy: about 4x faster, and faces at
    # normal distances are still plenty big enough to find.
    scale = min(1.0, FACE_SEARCH_WIDTH / w)
    small = cv2.resize(img, (round(w * scale), round(h * scale)),
                       interpolation=cv2.INTER_AREA) if scale < 1 else img
    sh, sw = small.shape[:2]
    if face_finder_name == "yunet":
        _face_finder.setInputSize((sw, sh))
        _, found = _face_finder.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        found = [] if found is None else [f[:4] for f in found]
    else:
        gray = cv2.equalizeHist(to_gray(small))
        found = _face_finder.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6,
                                              minSize=(30, 30))
    boxes = []
    for f in found:
        x, y, bw, bh = (int(round(v / scale)) for v in f)
        x, y = max(0, x), max(0, y)
        boxes.append((x, y, min(bw, w - x), min(bh, h - y)))
    return sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)


# ==========================================================================
# Hands (uses MediaPipe)
# ==========================================================================
_hand_finders = {}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index finger
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),
]


def _model_path(filename):
    folders = [os.environ.get("CAMP_MODELS", ""),
               os.path.expanduser("~/camp/models"),
               os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")]
    for folder in folders:
        path = os.path.join(folder, filename)
        if folder and os.path.exists(path):
            return os.path.abspath(path)
    raise CameraError(f"The model file {filename} is missing. Run the setup script again.")


@contextlib.contextmanager
def _quiet_stderr():
    """Hide the technical log messages MediaPipe prints while it starts up.
    (They come from C++ code, so we silence the terminal's error stream itself.)"""
    try:
        sys.stderr.flush()
        saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
    except OSError:
        yield
        return
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)


def _close_hand_finders():
    # Close MediaPipe while Python is still fully running, so stopping a
    # program doesn't print "Exception ignored in HandLandmarker.__del__".
    finders = list(_hand_finders.values())
    _hand_finders.clear()
    for finder in finders:
        try:
            finder.close()
        except Exception:
            pass
    del finders
    gc.collect()


def find_hands(img, max_hands=1):
    """Find hands. Returns a list of hands; each hand is a list of 21 (x, y) points.
    Point numbers: cam.WRIST=0, cam.THUMB_TIP=4, cam.INDEX_TIP=8, cam.MIDDLE_TIP=12,
    cam.RING_TIP=16, cam.PINKY_TIP=20 (and the *_KNUCKLE points below each tip)."""
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        with _quiet_stderr():
            import mediapipe as mp
    except ImportError:
        raise CameraError("Hand finding needs MediaPipe, which isn't installed on this Pi.")
    picture = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img))
    finder = _hand_finders.get(max_hands)
    if finder is None:
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=_model_path("hand_landmarker.task")),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=max_hands)
        with _quiet_stderr():
            finder = vision.HandLandmarker.create_from_options(options)
            result = finder.detect(picture)      # the first run prints warnings too
        if not _hand_finders:
            atexit.register(_close_hand_finders)
        _hand_finders[max_hands] = finder
    else:
        result = finder.detect(picture)
    h, w = img.shape[:2]
    return [[(int(p.x * w), int(p.y * h)) for p in hand] for hand in result.hand_landmarks]


def draw_hand(img, hand, color=CYAN):
    """Draw the dots and lines of a hand from find_hands()."""
    for a, b in HAND_CONNECTIONS:
        line(img, *hand[a], *hand[b], color=WHITE, line_width=2)
    for x, y in hand:
        circle(img, x, y, 5, color)
