# Day 2 - Activity 1: Snack guard
#
# Compare each picture with the one before it. Pixels that changed a lot
# mean something moved. If enough pixels changed, take a photo of the thief!

import time

import numpy as np

import cam

SENSITIVITY = 30       # how much a pixel must change to count (0-255)
ALARM_PIXELS = 4000    # how many changed pixels set off the alarm
COOLDOWN = 3           # seconds to wait between thief photos

previous = cam.to_gray(cam.blur(cam.get_frame()))
last_photo_time = 0
thieves = 0

while True:
    frame = cam.get_frame()
    gray = cam.to_gray(cam.blur(frame))       # blur hides tiny flickers

    # How different is each pixel from last time?
    difference = np.abs(gray.astype(int) - previous.astype(int))
    changed = difference > SENSITIVITY        # True where it changed a lot
    amount = changed.sum()                    # count the True pixels
    previous = gray                           # remember this picture for next time

    view = frame.copy()
    view[changed] = cam.RED                   # paint moving pixels red
    cam.text(view, f"Movement: {amount}", 10, 10)

    if amount > ALARM_PIXELS and time.time() - last_photo_time > COOLDOWN:
        thieves = thieves + 1
        cam.save(frame, f"thief_{thieves}.jpg")
        last_photo_time = time.time()

    if time.time() - last_photo_time < 1.5:
        cam.text(view, "SNACK THIEF DETECTED!", 10, 50, cam.RED, 1.2)

    cam.show(view)

# Level up ideas:
#   * Only watch part of the picture: changed[:, :320] = False ignores the left half
#   * Draw a box around the guarded area with cam.rectangle
#   * Print the time of each alarm:  time.strftime("%H:%M:%S")
