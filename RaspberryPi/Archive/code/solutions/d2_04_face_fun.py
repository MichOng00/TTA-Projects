# Day 2 - Activity 4: Face fun
#
# cam.find_faces gives a box (x, y, w, h) for each face. We place things
# using FRACTIONS of the box, so they fit big faces and small faces.
#
# Keys (click the live view first):
#   1 = sunglasses   2 = party hat   3 = mustache   4 = box   b = blur (privacy)

import cam


def sunglasses(frame, x, y, w, h):
    eye_y = y + h * 0.40
    left_x = x + w * 0.30
    right_x = x + w * 0.70
    size = w * 0.17
    cam.circle(frame, left_x, eye_y, size, cam.BLACK)
    cam.circle(frame, right_x, eye_y, size, cam.BLACK)
    cam.line(frame, left_x, eye_y, right_x, eye_y, cam.BLACK, w * 0.04)


def party_hat(frame, x, y, w, h):
    cam.triangle(frame,
                 x + w * 0.2, y + h * 0.05,     # bottom-left corner
                 x + w * 0.8, y + h * 0.05,     # bottom-right corner
                 x + w * 0.5, y - h * 0.7,      # the point at the top
                 cam.PINK)
    cam.circle(frame, x + w * 0.5, y - h * 0.7, w * 0.07, cam.YELLOW)


def mustache(frame, x, y, w, h):
    mouth_y = y + h * 0.75
    cam.ellipse(frame, x + w * 0.38, mouth_y, w * 0.30, h * 0.10, cam.BLACK)
    cam.ellipse(frame, x + w * 0.62, mouth_y, w * 0.30, h * 0.10, cam.BLACK)


def box(frame, x, y, w, h):
    cam.rectangle(frame, x, y, x + w, y + h, cam.GREEN)
    cam.text(frame, "HUMAN", x, y - 30, cam.GREEN, 0.8)


def blur_face(frame, x, y, w, h):
    face = frame[y:y + h, x:x + w]            # cut out just the face
    frame[y:y + h, x:x + w] = cam.blur(face, 25)


effects = {"1": sunglasses, "2": party_hat, "3": mustache, "4": box, "b": blur_face}
effect = sunglasses

while True:
    frame = cam.get_frame()

    pressed = cam.key()
    if pressed in effects:
        effect = effects[pressed]

    for (x, y, w, h) in cam.find_faces(frame):
        effect(frame, x, y, w, h)

    cam.show(frame)

# Level up ideas:
#   * Combine effects: call sunglasses AND party_hat
#   * Count the faces and write the number on the screen
#   * Different effect for each face: effects_list[index % len(effects_list)]
