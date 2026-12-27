# Day 2 - Activity 4: Face fun
#
# cam.find_faces gives a box (x, y, w, h) for each face. We place things
# using FRACTIONS of the box, so they fit big faces and small faces.
#   x + w * 0.5  = halfway across the face
#   y + h * 0.4  = 40% of the way down the face (about where the eyes are)
#
# Keys (click the live view first):
#   1 = sunglasses   2 = party hat   3 = mustache   4 = box   b = blur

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
    # TODO: a triangle that sits on top of the head.
    #   cam.triangle(frame, x1, y1, x2, y2, x3, y3, cam.PINK)
    #   The two bottom corners are near the top of the box (y),
    #   the point is ABOVE the box (smaller y), like y - h * 0.7
    pass


def mustache(frame, x, y, w, h):
    # TODO: two black ovals just below the middle of the face.
    #   cam.ellipse(frame, middle_x, middle_y, width, height, cam.BLACK)
    pass


def box(frame, x, y, w, h):
    cam.rectangle(frame, x, y, x + w, y + h, cam.GREEN)
    cam.text(frame, "HUMAN", x, y - 30, cam.GREEN, 0.8)


def blur_face(frame, x, y, w, h):
    # TODO: cut out the face, blur it, and put it back:
    #   face = frame[y:y + h, x:x + w]
    #   frame[y:y + h, x:x + w] = cam.blur(face, 25)
    pass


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
