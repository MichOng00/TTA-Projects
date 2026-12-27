# 00 — Setup: getting the Pis and laptops ready

Allow **one evening** for this the week before camp. Most of it is waiting on
installs. Do the **student laptop** part with the students (or their parents)
before Day 1 if you can, because it's the step most likely to eat class time.

---

## Prepare each Pi


### Copy the camp folder and run setup

From your laptop (swap in each Pi's name):

```bash
scp pi-vision-camp.zip student@pi01.local:~
ssh student@pi01.local
```

Then, on the Pi:

```bash
sudo apt-get install -y unzip      # if unzip is missing
unzip pi-vision-camp.zip
cd pi-vision-camp
bash setup/setup.sh                # on your own Pi:  bash setup/setup.sh --with-solutions
```

This takes about 10–15 minutes per Pi. You can run all five at once in
separate terminals. It:

- installs the system packages and a Python environment in `~/camp/.venv`
  (OpenCV 4, numpy, Pillow, MediaPipe)
- copies `cam.py` to `~/camp/lib` and makes `import cam` work everywhere
- copies the starter files to `~/camp/my_code` (and never overwrites existing ones)
- downloads the hand-tracking and face-finding models to `~/camp/models`
- writes VS Code settings so the right Python is picked automatically
- runs the check script at the end

**Then reboot the Pi** (`sudo reboot`) so the camera permission takes effect.

### Check each Pi

```bash
python ~/camp/check_pi.py --live
```

You want PASS on every line. Then open `http://pi01.local:8000` in your
laptop's browser: you should see the camera, with green boxes on faces and
lines on your hand. Press Ctrl+C to stop.

| If you see | It means |
|---|---|
| `WARN Face finder: haar` | The YuNet model didn't download. Faces still work, just less well. Re-run setup with internet |
| `FAIL MediaPipe` / `FAIL Hand finder` | Hand tracking isn't available. Everything except rock-paper-scissors works. See troubleshooting |
| `WARN Camera speed` under 20 | Try another USB port, the blue USB 3 ones first |
| Hand finder over ~80 ms | Rock-paper-scissors still works, but target-pop with `USE_FINGER = True` will feel laggy |

## How students work

- **Code:** VS Code, connected to their Pi, folder `~/camp/my_code`.
- **Run:** the ▶ button (top right), or `python d1_01_first_photo.py` in the
  VS Code terminal (**Terminal → New Terminal**). The terminal already uses the
  camp's Python.
- **Stop:** click in the terminal and press **Ctrl+C**.
- **See:** the browser tab `http://pi01.local:8000`. It reconnects by itself when
  they rerun a program, so they can leave it open all day.
- **Photos:** saved in a `photos` folder next to their code. Click one in VS Code to view it.

**Only one program can use the camera and the live view at a time.** If a student
sees *"The live view (port 8000) is already in use"*, they have a program still
running in another terminal. Find it and press Ctrl+C. If they can't find it,
`fuser -k 8000/tcp` stops whatever is using the live view.

## How `cam.py` works (for you, not the students)

- **Camera:** a background thread reads the USB camera (MJPEG, 640×480, 30 fps)
  and keeps only the newest picture, so photos are never stale. It picks the first
  `/dev/video*` that isn't the Pi's own hardware. Force one with `CAM_DEVICE=/dev/video0`.
  It skips the first 10 frames, because USB cameras start dark.
- **Colors are RGB.** OpenCV normally uses BGR; `cam` converts at the edges so
  `(255, 0, 0)` is red everywhere. If you show students raw OpenCV calls, use
  `cv2.COLOR_RGB2...` conversions.
- **Live view:** a tiny web server on port 8000 streams whatever was last passed to
  `cam.show()`. The page posts key presses to `/key` and clicks to `/click`, which
  `cam.key()` / `cam.click()` read from a queue.
- **`get_frame()` waits for the next new frame**, so `while True` loops run at
  camera speed instead of spinning.
- **Faces:** YuNet (an OpenCV neural network) if `~/camp/models/face_detection_yunet_2023mar.onnx`
  exists, otherwise the classic Haar cascade.
- **Hands:** the MediaPipe Hand Landmarker, model in `~/camp/models/hand_landmarker.task`.
- **Testing without a camera:** `CAM_FAKE=1 python something.py` uses a pretend
  camera (a moving orange ball, hue 15). Handy for checking code at home.
- **Ctrl+C** prints "Stopped." instead of a scary traceback, and camera errors
  print a plain-English message.
