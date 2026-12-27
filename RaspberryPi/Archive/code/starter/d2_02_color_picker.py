# Day 2 - Activity 2: Color picker (a tool - no changes needed)
#
# Hold up a brightly colored object and click on it in the live view.
# The picker tells you its HUE (its color as a number) and dims everything
# that doesn't match, so you can see what the computer will track.
#
#   Hue guide (0-180): red 0 or 180, orange 15, yellow 30, green 60,
#                      cyan 90, blue 120, purple 150, pink 165

import cam

spot = None

print("Click your object in the live view.")

while True:
    frame = cam.get_frame()

    clicked = cam.click()
    if clicked is not None:
        spot = clicked
        hue, saturation, brightness = cam.color_at(frame, spot[0], spot[1])
        print(f"Hue {hue}   saturation {saturation}   brightness {brightness}")
        if saturation < 100:
            print("  (That color is quite pale - a brighter, stronger color tracks better.)")

    if spot is not None:
        hue, saturation, brightness = cam.color_at(frame, spot[0], spot[1])
        matches = cam.color_mask(frame, hue)
        frame[~matches] = frame[~matches] // 4      # dim everything that doesn't match
        cam.circle(frame, spot[0], spot[1], 12, cam.WHITE, fill=False)
        cam.text(frame, f"hue {hue}", 10, 10)

    cam.show(frame)
