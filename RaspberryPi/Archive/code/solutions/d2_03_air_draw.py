# Day 2 - Activity 3: Air drawing
#
# Find all the pixels that match your object's color, take their average
# position, and draw a line from where it was to where it is now.
#
# Keys (click the live view first):
#   space = pen up / pen down     c = clear     1-4 = brush color

import numpy as np

import cam

HUE = 15            # <- your object's hue, from the color picker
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
        x = int(xs.mean())                # average position = middle of the object
        y = int(ys.mean())
        if pen_down and last is not None:
            cam.line(canvas, last[0], last[1], x, y, brush, 8)
        last = (x, y)
        cam.circle(frame, x, y, 14, brush, fill=False)
    else:
        last = None                       # lost it: don't join up the lines

    pressed = cam.key()
    if pressed == "c":
        canvas[:] = 0
    elif pressed == "space":
        pen_down = not pen_down
    elif pressed == "1":
        brush = cam.YELLOW
    elif pressed == "2":
        brush = cam.PINK
    elif pressed == "3":
        brush = cam.CYAN
    elif pressed == "4":
        brush = cam.GREEN

    painted = canvas.any(axis=2)          # True wherever we've painted
    frame[painted] = canvas[painted]      # copy the painting on top of the camera
    cam.text(frame, "pen down" if pen_down else "pen up", 10, 10)
    cam.show(frame)

# Level up ideas:
#   * Press s to save your drawing:  cam.save(canvas, "drawing.jpg")
#   * An eraser color: paint with (0, 0, 0)
#   * Jumpy? Use cam.find_color(frame, HUE), which ignores stray specks
