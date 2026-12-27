# Day 3 project: Intruder alarm
#
# STARTER VERSION: it already runs! Fill in the TODOs to finish it,
# then try the level-up ideas at the bottom.
#
# Builds on the snack guard. Arm it, walk away, and it collects evidence:
# a photo of every intrusion, plus a WANTED poster if it can see a face.
#
# Keys (click the live view first):
#   a = arm (10 seconds to leave)    d = disarm    g = GIF of all evidence

import time

import numpy as np

import cam

SENSITIVITY = 30
ALARM_PIXELS = 4000
COOLDOWN = 3
ARM_DELAY = 10

armed = False
arm_time = 0
last_alarm = 0
evidence = []
posters = 0


def movement(gray, previous):
    difference = np.abs(gray.astype(int) - previous.astype(int))
    return (difference > SENSITIVITY).sum()


def wanted_poster(frame, face_box):
    """A cream-colored WANTED poster with the face in the middle."""
    x, y, w, h = face_box
    # Grow the box a bit so we get the whole head
    x1, y1 = max(0, x - w // 4), max(0, y - h // 3)
    x2, y2 = min(frame.shape[1], x + w + w // 4), min(frame.shape[0], y + h + h // 4)
    face = cam.resize(frame[y1:y2, x1:x2], 280, 320)

    poster = np.full((520, 360, 3), (240, 225, 190), dtype=np.uint8)
    cam.text(poster, "WANTED", 70, 20, (120, 40, 20), 1.8)
    poster[100:420, 40:320] = face
    cam.rectangle(poster, 40, 100, 320, 420, (120, 40, 20), line_width=4)
    cam.text(poster, "for snack theft", 75, 440, (120, 40, 20), 0.8)
    cam.text(poster, time.strftime("%H:%M:%S"), 120, 480, (120, 40, 20), 0.8)
    return poster


previous = cam.to_gray(cam.blur(cam.get_frame()))

while True:
    frame = cam.get_frame()
    gray = cam.to_gray(cam.blur(frame))
    amount = movement(gray, previous)
    previous = gray
    view = frame.copy()

    pressed = cam.key()
    if pressed == "a" and not armed:
        armed = True
        arm_time = time.time() + ARM_DELAY
    elif pressed == "d":
        armed = False
    # TODO 1: when g is pressed (and there is evidence), make a GIF of the evidence


    now = time.time()
    if armed and now < arm_time:
        cam.text(view, f"Arming in {int(arm_time - now) + 1}... leave now!", 10, 10, cam.YELLOW)
    elif armed:
        cam.text(view, "ARMED", 10, 10, cam.RED)
        if amount > ALARM_PIXELS and now - last_alarm > COOLDOWN:
            last_alarm = now
            # TODO 2: add frame.copy() to the evidence list and save the frame
            #         as f"intruder_{len(evidence)}.jpg"

            # TODO 3: find faces in the frame. If there are any, add 1 to posters
            #         and save wanted_poster(frame, faces[0]) as f"wanted_{posters}.jpg"
            pass
        if now - last_alarm < 1.5 and int(now * 4) % 2 == 0:
            view[:, :, 0] = 255                       # flash red
            cam.text(view, "INTRUDER!", 150, 200, cam.WHITE, 2)
    else:
        cam.text(view, "Disarmed   a = arm", 10, 10, cam.GREEN)

    cam.text(view, f"Evidence: {len(evidence)}   Posters: {posters}", 10, 440, cam.WHITE, 0.7)
    cam.show(view)

# Level up ideas:
#   * A secret "disarm" gesture: show a color the alarm knows (Day 2 color code)
#   * Ignore small movements far away: only count the bottom half of the picture
#   * Keep a log: print the time of every alarm into a text file
