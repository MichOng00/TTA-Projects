# Day 1 - Activity 2: Stop-motion movie
#
# Open the live view in your browser to see the camera.
# Move something a tiny bit, press Enter, repeat. Type q (then Enter) to finish.
# Stuck in a loop? Press Ctrl+C in the terminal to stop.

import cam

cam.preview()        # keep the live view showing the camera while we wait
frames = []          # an empty list: we'll add each photo to it

print("Press Enter to take a frame. Type q and press Enter to finish.")

while True:
    answer = input(f"Frame {len(frames) + 1}: ")

    # TODO 1: If the answer is "q", leave the loop.
    #     if answer == "q":
    #         break


    # TODO 2: Take a photo and add it to the end of the frames list.
    #     frames.append(cam.snap())


    print("  got it! You have", len(frames), "frames.")

# TODO 3: If there are any frames, make them into a GIF:
#     cam.make_gif(frames, "my_movie.gif", fps=4)
