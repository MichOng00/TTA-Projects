# Day 2 - Activity 3: Air drawing
#
# Find all the pixels that match your object's color, take their average
# position, and draw a line from where it was to where it is now.
#
# Keys (click the live view first):  c = clear

import numpy as np

import cam

HUE = 15            # TODO: your object's hue, from the color picker
MIN_PIXELS = 300    # ignore it if fewer pixels than this match

canvas = np.zeros_like(cam.get_frame())   # a black picture to paint on
brush = cam.YELLOW
pen_down = True
last = None         # where the object was last time (None = nowhere)

while True:
    frame = cam.get_frame()

    matches = cam.color_mask(frame, HUE)
    ys, xs = np.nonzero(matches)          # the positions of every matching pixel

    if len(xs) > MIN_PIXELS:
        # TODO 1: The middle of the object is the AVERAGE position.
        #     x = int(xs.mean())   and   y = int(ys.mean())
        x = 0
        y = 0

        # TODO 2: If the pen is down and we know where it was last time,
        # draw a line on the canvas from last to (x, y):
        #     cam.line(canvas, last[0], last[1], x, y, brush, 8)


        last = (x, y)
        cam.circle(frame, x, y, 14, brush, fill=False)
    else:
        last = None                       # lost it: don't join up the lines

    pressed = cam.key()
    if pressed == "c":
        canvas[:] = 0
    # TODO 3: space = pen up/down (pen_down = not pen_down), 1-4 = brush colors


    painted = canvas.any(axis=2)          # True wherever we've painted
    frame[painted] = canvas[painted]      # copy the painting on top of the camera
    cam.show(frame)
