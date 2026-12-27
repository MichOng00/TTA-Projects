# Day 1 - Activity 4: Live filters
#
# Loops over every pixel are slow. numpy can change ALL pixels at once,
# which is fast enough for live video (30 pictures per second!).
# Open the live view, click the picture, and use the left/right arrow keys.

import cam


def invert(frame):
    return 255 - frame                    # every number, all at once


def no_red(frame):
    frame[:, :, 0] = 0                    # channel 0 is red: turn it all off
    return frame


def gray(frame):
    brightness = cam.to_gray(frame)       # one number per pixel
    frame[:, :, 0] = brightness           # put it in red...
    frame[:, :, 1] = brightness           # ...green...
    frame[:, :, 2] = brightness           # ...and blue
    return frame


def two_tone(frame):
    bright = cam.to_gray(frame) > 128     # True/False for every pixel
    frame[bright] = cam.YELLOW            # change only the True pixels
    frame[~bright] = (40, 0, 80)          # ~ means "not"
    return frame


def posterize(frame):
    return (frame // 64) * 64             # only 4 levels per color


def mirror_world(frame):
    width = frame.shape[1]
    left_half = frame[:, : width // 2]
    frame[:, width // 2:] = left_half[:, ::-1]   # [::-1] flips it
    return frame


filters = [invert, no_red, gray, two_tone, posterize, mirror_world]
current = 0

while True:
    frame = cam.get_frame()

    pressed = cam.key()
    if pressed == "right":
        current = current + 1
    if pressed == "left":
        current = current - 1
    current = current % len(filters)      # wrap around: after the last, go to the first

    choice = filters[current]
    result = choice(frame)
    cam.text(result, choice.__name__, 10, 10)   # every function knows its own name
    cam.show(result)

# Simpler version, for just one filter:
#   cam.live(invert)
