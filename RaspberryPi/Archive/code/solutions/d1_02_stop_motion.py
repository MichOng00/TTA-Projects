# Day 1 - Activity 2: Stop-motion movie
#
# Open the live view in your browser to see the camera.
# Move something a tiny bit, press Enter, repeat. Type q (then Enter) to finish.

import cam

cam.preview()        # keep the live view showing the camera while we wait
frames = []          # an empty list: we'll add each photo to it

print("Press Enter to take a frame. Type q and press Enter to finish.")

while True:
    answer = input(f"Frame {len(frames) + 1}: ")
    if answer == "q":
        break                      # leave the loop
    frames.append(cam.snap())      # add a photo to the end of the list
    print("  got it! You have", len(frames), "frames.")

if len(frames) > 0:
    cam.make_gif(frames, "my_movie.gif", fps=4)
    print("Open photos/my_movie.gif to watch it!")
else:
    print("No frames, no movie!")

# Level up ideas:
#   * Ask how fast the movie should be:  fps = int(input("Speed? "))
#   * Type "u" to undo the last frame:   frames.pop()
#   * Make it play forwards then backwards:  frames + frames[::-1]
