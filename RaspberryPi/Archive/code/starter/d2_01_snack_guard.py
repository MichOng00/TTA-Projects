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

    # TODO 1: How different is each pixel from last time?
    #     difference = np.abs(gray.astype(int) - previous.astype(int))
    #     changed = difference > SENSITIVITY
    changed = gray > 999                      # placeholder: nothing has changed

    amount = changed.sum()                    # count the True pixels

    # TODO 2: remember this picture for next time (previous = ...)


    view = frame.copy()
    view[changed] = cam.RED                   # paint moving pixels red
    cam.text(view, f"Movement: {amount}", 10, 10)

    # TODO 3: If amount is more than ALARM_PIXELS, and it's been more than
    # COOLDOWN seconds since the last photo (time.time() - last_photo_time):
    #     * add 1 to thieves
    #     * save the frame as f"thief_{thieves}.jpg"
    #     * set last_photo_time to time.time()


    if time.time() - last_photo_time < 1.5:
        cam.text(view, "SNACK THIEF DETECTED!", 10, 50, cam.RED, 1.2)

    cam.show(view)
