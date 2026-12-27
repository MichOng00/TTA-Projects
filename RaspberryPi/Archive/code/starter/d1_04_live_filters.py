# Day 1 - Activity 4: Live filters
#
# Loops over every pixel are slow. numpy can change ALL pixels at once,
# which is fast enough for live video (30 pictures per second!).
# Open the live view in your browser to see it.

import cam


def invert(frame):
    return 255 - frame                    # every number, all at once


def no_red(frame):
    # TODO: channel 0 is red. Set it to 0 everywhere:  frame[:, :, 0] = 0
    return frame


def gray(frame):
    brightness = cam.to_gray(frame)       # one number per pixel
    # TODO: put brightness into all three channels (0, 1 and 2)
    return frame


def two_tone(frame):
    bright = cam.to_gray(frame) > 128     # True/False for every pixel
    # TODO: frame[bright] = cam.YELLOW   and   frame[~bright] = (40, 0, 80)
    return frame


def posterize(frame):
    # TODO: only keep 4 levels per color:  return (frame // 64) * 64
    return frame


# Change the name inside the brackets to try each filter:
cam.live(invert)


# PART 2: switch filters with the arrow keys.
# Delete the cam.live(...) line above, then remove the # from these lines.
#
# filters = [invert, no_red, gray, two_tone, posterize]
# current = 0
#
# while True:
#     frame = cam.get_frame()
#     pressed = cam.key()
#     if pressed == "right":
#         current = current + 1
#     if pressed == "left":
#         current = current - 1
#     current = current % len(filters)
#
#     choice = filters[current]
#     result = choice(frame)
#     cam.text(result, choice.__name__, 10, 10)
#     cam.show(result)
