"""Try live webcam filters on a laptop.

Install OpenCV with: pip install opencv-python
Use the left/right arrow keys or a/d to change filters; press q to quit.
"""

import cv2


def to_gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

def invert(frame):
    return 255 - frame

def no_red(frame):
    frame[:, :, 0] = 0
    return frame

def gray(frame):
    brightness = to_gray(frame)
    frame[:, :, 0] = brightness
    frame[:, :, 1] = brightness
    frame[:, :, 2] = brightness
    return frame

def two_tone(frame):
    bright = to_gray(frame) > 128
    frame[bright] = (255, 230, 0)
    frame[~bright] = (40, 0, 80)
    return frame

def posterize(frame):
    return (frame // 64) * 64

def mirror_world(frame):
    width = frame.shape[1]
    left_half = frame[:, : width // 2]
    frame[:, width // 2:] = left_half[:, ::-1]
    return frame



filters = [invert, no_red, gray, two_tone, posterize, mirror_world]
current = 0
cap = cv2.VideoCapture(0)

print("Use a/d to change filters; press q to quit.")
try:
    while True:
        ok, frame = cap.read()

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        choice = filters[current]
        result = choice(frame)
        display = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)

        cv2.putText(
            display, choice.__name__, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (255, 255, 255), 2, cv2.LINE_AA,
        )
        cv2.imshow("Live filters", display)

        key = cv2.waitKeyEx(1)
        if key == ord("q"):
            break
        if key == ord("d"):
            current = (current + 1) % len(filters)
        elif key == ord("a"):
            current = (current - 1) % len(filters)
finally:
    cap.release()
    cv2.destroyAllWindows()

