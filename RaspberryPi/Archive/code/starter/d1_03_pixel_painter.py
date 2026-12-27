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
# TODO 1: print the middle pixel too (hint: height // 2 and width // 2)


# 2. Change one pixel, then a whole row.
small[10, 10] = [255, 0, 0]          # one red pixel
# TODO 2: use a for loop to make row 5 green, all the way across
#     for x in range(width):
#         small[5, x] = ...


# 3. Visit EVERY pixel with two loops (one inside the other).
for y in range(height):
    for x in range(width):
        red, green, blue = small[y, x]
        # int() turns them into normal numbers so adding them doesn't overflow
        brightness = (int(red) + int(green) + int(blue)) // 3

        # TODO 3: if the pixel is bright (more than 128), make it yellow [255, 230, 0]
        #         otherwise make it dark purple [40, 0, 80]


# Make it big again (blocky, like pixel art) and save it.
big = cam.resize(small, 640, 480, smooth=False)
cam.save(big, "two_tone.jpg")

# Try your own rule! Ideas:
#   * Swap colors:   small[y, x] = [blue, red, green]
#   * Negative:      small[y, x] = [255 - red, 255 - green, 255 - blue]
#   * Three levels instead of two: add an elif
