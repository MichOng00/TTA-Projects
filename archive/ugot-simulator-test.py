from ugot import ugot

got = ugot.UGOT()
got.initialize('127.0.0.1')  # the simulator, instead of your robot

got.load_models(["color_recognition"])

while True:
    print(got.get_color_total_info())
    got.mecanum_turn_speed(2, 30)
    if got.get_color_total_info()[0] == "Red":
        got.show_light_rgb_effect(255, 0, 0, 0)
    else:
        got.show_light_rgb_effect(0, 255, 0, 0)
