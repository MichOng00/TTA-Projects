# Day 3 project: Photo booth
#
# A live preview with face effects, a 3-2-1 countdown, a flash, and a
# 4-photo strip like a real photo booth.
#
# Keys (click the live view first):
#   1-4 = choose effect     space = one photo     s = photo strip (4 photos)

import time

import numpy as np

import cam


# --- Face effects (from Day 2) --------------------------------------------
def sunglasses(frame, x, y, w, h):
    eye_y = y + h * 0.40
    cam.circle(frame, x + w * 0.30, eye_y, w * 0.17, cam.BLACK)
    cam.circle(frame, x + w * 0.70, eye_y, w * 0.17, cam.BLACK)
    cam.line(frame, x + w * 0.30, eye_y, x + w * 0.70, eye_y, cam.BLACK, w * 0.04)


def party_hat(frame, x, y, w, h):
    cam.triangle(frame, x + w * 0.2, y + h * 0.05, x + w * 0.8, y + h * 0.05,
                 x + w * 0.5, y - h * 0.7, cam.PINK)
    cam.circle(frame, x + w * 0.5, y - h * 0.7, w * 0.07, cam.YELLOW)


def mustache(frame, x, y, w, h):
    cam.ellipse(frame, x + w * 0.38, y + h * 0.75, w * 0.30, h * 0.10, cam.BLACK)
    cam.ellipse(frame, x + w * 0.62, y + h * 0.75, w * 0.30, h * 0.10, cam.BLACK)


def nothing(frame, x, y, w, h):
    pass


effects = {"1": nothing, "2": sunglasses, "3": party_hat, "4": mustache}
effect = nothing


def decorated_frame():
    """A camera picture with the current effect on every face."""
    frame = cam.get_frame()
    for (x, y, w, h) in cam.find_faces(frame):
        effect(frame, x, y, w, h)
    return frame


# --- Taking photos ---------------------------------------------------------
def countdown_and_take():
    for number in ["3", "2", "1"]:
        end = time.time() + 0.8
        while time.time() < end:
            frame = decorated_frame()
            cam.text(frame, number, 280, 160, cam.WHITE, 5)
            cam.show(frame)
    photo = decorated_frame()
    cam.show(np.full_like(photo, 255))     # a white flash!
    time.sleep(0.15)
    return photo


def make_strip(photos):
    """Stack photos on top of each other with a white border."""
    border = 12
    pieces = []
    for photo in photos:
        small = cam.shrink(photo, 320)
        padded = np.full((small.shape[0] + border, small.shape[1] + 2 * border, 3),
                         255, dtype=np.uint8)
        padded[border:, border:-border] = small
        pieces.append(padded)
    strip = np.vstack(pieces)
    bottom = np.full((70, strip.shape[1], 3), 255, dtype=np.uint8)
    cam.text(bottom, "PI PHOTO BOOTH", 40, 22, cam.PURPLE, 0.9)
    return np.vstack([strip, bottom])


def show_for(picture, seconds):
    cam.show(picture)
    time.sleep(seconds)


while True:
    frame = decorated_frame()
    cam.text(frame, "SPACE = photo   S = strip   1-4 = effects", 10, 10, cam.WHITE, 0.6)
    cam.show(frame)

    pressed = cam.key()
    if pressed in effects:
        effect = effects[pressed]
    elif pressed == "space":
        photo = countdown_and_take()
        cam.save(photo)
        show_for(photo, 2)
    elif pressed == "s":
        photos = []
        for shot in range(4):
            photos.append(countdown_and_take())
            show_for(photos[-1], 0.8)
        strip = make_strip(photos)
        cam.save(strip, "strip_" + time.strftime("%H-%M-%S") + ".jpg")
        show_for(strip, 4)

# Level up ideas:
#   * Add a color filter from Day 1 to the effects
#   * Make a GIF from the strip photos with cam.make_gif
#   * Only take the photo when everyone is smiling... (hard!)
