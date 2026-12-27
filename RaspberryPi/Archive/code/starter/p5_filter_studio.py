# Day 3 project: Filter studio
#
# STARTER VERSION: it already runs! Fill in the TODOs to finish it,
# then try the level-up ideas at the bottom.
#
# Your Day 1 filters, turned into an app: switch filters with the arrow
# keys, save snapshots, and record short GIFs.
#
# Keys (click the live view first):
#   left/right = change filter    space = snapshot    g = record a 2-second GIF

import time

import cam


def normal(frame):
    return frame


def invert(frame):
    return 255 - frame


# TODO 1: paste in your filters from Day 1 (and invent new ones!),
# then add them to the filters list below.


def pixel_art(frame):
    tiny = cam.shrink(frame, 64)
    return cam.resize(tiny, frame.shape[1], frame.shape[0], smooth=False)


def pop_art(frame):
    """Four small copies, each with a different color channel turned off."""
    small = cam.shrink(frame, frame.shape[1] // 2)
    h, w = small.shape[0], small.shape[1]
    out = frame.copy()
    for number, (row, col) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        tile = small.copy()
        if number < 3:
            tile[:, :, number] = 0
        out[row * h:(row + 1) * h, col * w:(col + 1) * w] = tile
    return out


filters = [normal, invert, pixel_art, pop_art]
current = 0
recording = []
record_until = 0

while True:
    frame = cam.get_frame()
    pressed = cam.key()
    if pressed == "right":
        current = (current + 1) % len(filters)
    elif pressed == "left":
        current = (current - 1) % len(filters)

    result = filters[current](frame)

    # TODO 2: when space is pressed, save the result with cam.save(result)
    if pressed == "g" and not recording:
        record_until = time.time() + 2
        recording = [result.copy()]
    elif recording:
        recording.append(result.copy())
        if time.time() > record_until:
            cam.make_gif(recording[::3], fps=10)   # every 3rd frame keeps it small
            recording = []

    view = result.copy()
    cam.text(view, filters[current].__name__, 10, 10)
    if recording:
        cam.circle(view, view.shape[1] - 25, 25, 10, cam.RED)
    cam.show(view)

# Level up ideas:
#   * Write a brand-new filter and add it to the list
#   * Combine two filters: return posterize(invert(frame))
#   * A face filter from Day 2 as one of the choices
