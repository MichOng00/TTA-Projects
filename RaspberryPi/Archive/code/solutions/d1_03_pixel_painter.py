# Day 1 - Activity 3: Pixel painter
#
# Every pixel is three numbers: [red, green, blue], each from 0 to 255.
# We'll visit every single pixel with a loop and change it.

import cam

photo = cam.snap()
small = cam.shrink(photo, 160)      # 160 x 120 pixels, so our loops are quick
height = small.shape[0]
width = small.shape[1]

# 1. Look at one pixel. small[y, x]: y goes DOWN, x goes ACROSS.
print("Top-left pixel:", small[0, 0])
print("Middle pixel:  ", small[height // 2, width // 2])

# 2. Change one pixel, then a whole row.
small[10, 10] = [255, 0, 0]          # one red pixel
for x in range(width):
    small[5, x] = [0, 255, 0]        # a green line across row 5

# 3. Visit EVERY pixel with two loops (one inside the other).
for y in range(height):
    for x in range(width):
        red, green, blue = small[y, x]
        # int() turns them into normal numbers so adding them doesn't overflow
        brightness = (int(red) + int(green) + int(blue)) // 3
        if brightness > 128:
            small[y, x] = [255, 230, 0]    # bright pixels become yellow
        else:
            small[y, x] = [40, 0, 80]      # dark pixels become dark purple

# Make it big again (blocky, like pixel art) and save it.
big = cam.resize(small, 640, 480, smooth=False)
cam.save(big, "two_tone.jpg")

# Try your own rule! Some ideas:
#   * Swap colors:          small[y, x] = [blue, red, green]
#   * Negative:             small[y, x] = [255 - red, 255 - green, 255 - blue]
#   * Only keep red:        small[y, x] = [red, 0, 0]
#   * Three levels instead of two: add an elif
#
# Challenge: try the loops on the full-size photo instead of the small one.
# How long does it take? (We'll fix that in the next activity.)
