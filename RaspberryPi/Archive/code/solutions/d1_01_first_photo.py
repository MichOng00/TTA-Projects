# Day 1 - Activity 1: Your first photo
#
# Run it, then open the "photos" folder on the left and click your photo.

import cam

photo = cam.snap()                       # take a photo
cam.save(photo, "my_first_photo.jpg")    # save it in the photos folder

# A photo is a grid of numbers. How big is the grid?
height = photo.shape[0]
width = photo.shape[1]
print("My photo is", width, "pixels wide and", height, "pixels tall.")
print("That's", width * height, "pixels!")

# Level up: take three photos, one second apart.
import time

for number in range(3):
    print("Photo", number + 1, "...")
    time.sleep(1)
    cam.save(cam.snap(), f"burst_{number + 1}.jpg")
