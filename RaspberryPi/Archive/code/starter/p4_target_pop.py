# Day 3 project: Target pop
#
# STARTER VERSION: it already runs! Fill in the TODOs to finish it,
# then try the level-up ideas at the bottom.
#
# Pop as many targets as you can in 30 seconds by moving a colored object
# (or your finger!) onto them. Targets get smaller as your score goes up.
#
# Click the live view and press SPACE to start.

import math
import random
import time

import cam

HUE = 15               # your object's hue, from the color picker
USE_FINGER = False     # True = use your pointing finger instead of a colored object
GAME_SECONDS = 30

best = 0


def find_pointer(frame):
    """Where is the pointer? Returns (x, y), or None if it can't be seen."""
    if USE_FINGER:
        hands = cam.find_hands(frame)
        if hands:
            return hands[0][cam.INDEX_TIP]
        return None
    found = cam.find_color(frame, HUE)
    if found:
        x, y, size = found
        return (x, y)
    return None


def new_target(frame, score):
    height, width = frame.shape[0], frame.shape[1]
    radius = 50
    # TODO 1: make the radius smaller as the score goes up (but never below 20)
    # TODO 2: pick a random x and y, at least radius away from the edges:
    #   random.randint(smallest, biggest)
    x = width // 2
    y = height // 2
    return (x, y, radius)


def play():
    global best
    score = 0
    frame = cam.get_frame()
    target = new_target(frame, score)
    end = time.time() + GAME_SECONDS

    while time.time() < end:
        frame = cam.get_frame()
        tx, ty, radius = target
        cam.circle(frame, tx, ty, radius, cam.RED)
        cam.circle(frame, tx, ty, radius * 0.6, cam.WHITE)
        cam.circle(frame, tx, ty, radius * 0.25, cam.RED)

        pointer = find_pointer(frame)
        if pointer is not None:
            px, py = pointer
            cam.circle(frame, px, py, 10, cam.YELLOW)
            # TODO 3: if the pointer is inside the target (its distance from the
            # target's middle is less than radius), add 1 to score and make a new target.
            #   math.dist((px, py), (tx, ty)) gives the distance
            pass

        left = int(end - time.time()) + 1
        cam.text(frame, f"Score {score}    Time {left}", 10, 10)
        cam.show(frame)

    best = max(best, score)
    finish = time.time() + 4
    while time.time() < finish:
        frame = cam.get_frame()
        cam.text(frame, f"Score: {score}", 160, 160, cam.YELLOW, 2)
        cam.text(frame, f"Best:  {best}", 160, 240, cam.WHITE, 1.5)
        cam.show(frame)


while True:
    frame = cam.get_frame()
    pointer = find_pointer(frame)
    if pointer is not None:
        cam.circle(frame, pointer[0], pointer[1], 10, cam.YELLOW)
    cam.text(frame, f"SPACE to start     Best: {best}", 10, 10)
    cam.show(frame)
    if cam.key() == "space":
        play()

# Level up ideas:
#   * Bonus gold targets worth 3 points that disappear after 2 seconds
#   * A bomb target that you must NOT touch
#   * Moving targets: change tx and ty a little every frame
