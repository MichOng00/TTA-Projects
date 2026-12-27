# Day 1 - Activity 5: ASCII camera
#
# Live video made of letters, right in the terminal!
# Make the terminal panel big first (drag its top edge up).
# Too big for your terminal? Make COLUMNS smaller.

import cam

CHARACTERS = " .:-=+*#%@"     # from dark to bright
COLUMNS = 80                  # how many characters across
ROWS = COLUMNS * 3 // 8       # characters are tall, so we need fewer rows

print("\033[2J")              # clear the terminal

while True:
    frame = cam.get_frame()
    small = cam.resize(frame, COLUMNS, ROWS)
    brightness = cam.to_gray(small)          # one number (0-255) per pixel

    lines = []
    for row in brightness:
        line = ""
        for value in row:
            # 0 (dark) -> first character, 255 (bright) -> last character
            index = int(value) * (len(CHARACTERS) - 1) // 255
            line = line + CHARACTERS[index]
        lines.append(line)

    print("\033[H" + "\n".join(lines))       # \033[H jumps back to the top-left

# Level up ideas:
#   * Try other characters: " .oO@" or " ░▒▓█" or your own
#   * Light-colored terminal? Reverse the characters: CHARACTERS[::-1]
#   * Show only the edges: only print a character when value > 128
