"""Make a stop-motion GIF with your laptop's webcam.

Install dependencies with: pip install opencv-python pillow
Press Enter in the camera window to take a frame; press q to finish.
"""

import cv2
from PIL import Image

cap = cv2.VideoCapture(0)

frames = []
print("Press Enter in the camera window to take a frame. Press q to finish.")

try:
    while True:
        ok, frame = cap.read()

        cv2.imshow("Stop motion", frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (10, 13):
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            print(f"  got it! You have {len(frames)} frames.")
        elif key == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()

if frames:
    images = [Image.fromarray(frame) for frame in frames]
    images[0].save(
        "my_movie.gif",
        save_all=True,
        append_images=images[1:],
        duration=250,
        loop=0,
    )
    print("Open my_movie.gif to watch it!")
else:
    print("No frames, no movie!")
