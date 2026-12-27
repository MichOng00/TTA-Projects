"""Pi Vision Camp - check that this Pi is ready.

    python ~/camp/check_pi.py          # quick check
    python ~/camp/check_pi.py --live   # then keep running: live camera + faces + hands in the browser
"""

import platform
import sys
import time

results = []


def report(ok, what, detail=""):
    mark = {True: "PASS", False: "FAIL", None: "WARN"}[ok]
    results.append(ok)
    print(f"[{mark}] {what}" + (f": {detail}" if detail else ""))


print(f"Python {platform.python_version()} on {platform.machine()}")

try:
    import cv2
    import numpy as np
    report(True, "OpenCV", cv2.__version__)
except Exception as error:
    report(False, "OpenCV", str(error))
    sys.exit(1)

try:
    import cam
    report(True, "cam.py helper", cam.__file__)
except Exception as error:
    report(False, "cam.py helper", f"{error} (is ~/camp/lib in the Python path?)")
    sys.exit(1)

# Camera
frame = None
try:
    frame = cam.snap()
    report(True, "Camera", f"{cam.camera_name()}, {frame.shape[1]}x{frame.shape[0]}")
    count, start = 0, time.time()
    while time.time() - start < 3:
        cam.get_frame()
        count += 1
    fps = count / (time.time() - start)
    report(fps > 20 or None, "Camera speed", f"{fps:.0f} pictures per second")
    report(frame.mean() > 15 or None, "Camera brightness",
           f"average {frame.mean():.0f} of 255" + ("" if frame.mean() > 15 else " - lens covered or dark room?"))
    cam.save(frame, "check_photo.jpg")
except Exception as error:
    report(False, "Camera", str(error))

# Faces
if frame is not None:
    try:
        faces = cam.find_faces(frame)            # first call loads the model
        start = time.time()
        for _ in range(5):
            cam.find_faces(frame)
        took = (time.time() - start) / 5 * 1000
        finder = cam.face_finder_name
        report(True if finder == "yunet" else None, "Face finder",
               f"{finder}, {took:.0f} ms, {len(faces)} face(s) in the test photo"
               + ("" if finder == "yunet" else " - YuNet model missing, using the older finder"))
    except Exception as error:
        report(False, "Face finder", str(error))

# Hands
try:
    import mediapipe
    report(True, "MediaPipe", getattr(mediapipe, "__version__", "installed"))
    if frame is not None:
        cam.find_hands(frame)                     # first call loads the model
        start = time.time()
        for _ in range(5):
            cam.find_hands(frame)
        took = (time.time() - start) / 5 * 1000
        report(True, "Hand finder", f"{took:.0f} ms per picture")
except ImportError:
    report(False, "MediaPipe", "not installed - rock-paper-scissors won't work")
except Exception as error:
    report(False, "Hand finder", str(error))

# Live view
try:
    cam.show(frame if frame is not None else np.zeros((480, 640, 3), np.uint8))
    report(True, "Live view", f"port {cam.PORT}")
except Exception as error:
    report(False, "Live view", str(error))

print()
if False in results:
    print("Some checks FAILED - see above.")
elif None in results:
    print("Ready, with warnings - see above.")
else:
    print("All good! This Pi is ready for camp.")

if "--live" in sys.argv:
    print("\nShowing the camera with faces and hands. Press Ctrl+C to stop.")
    last = time.time()
    while True:
        frame = cam.get_frame()
        for (x, y, w, h) in cam.find_faces(frame):
            cam.rectangle(frame, x, y, x + w, y + h, cam.GREEN)
        try:
            for hand in cam.find_hands(frame):
                cam.draw_hand(frame, hand)
        except Exception:
            pass
        now = time.time()
        cam.text(frame, f"{1 / max(now - last, 1e-3):.0f} fps", 10, 10)
        last = now
        cam.show(frame)
