# Day 3 project: Rock, paper, scissors against the Pi
#
# STARTER VERSION: it already runs! Fill in the TODOs to finish it,
# then try the level-up ideas at the bottom.
#
# cam.find_hands finds 21 points on your hand. A finger is "up" when its
# tip is farther from your wrist than its knuckle is.
#   0 fingers up = rock     2 fingers up = scissors     4 fingers up = paper
#
# Click the live view, press SPACE to play. Hold your hand up facing the camera.

import math
import random
import time
from collections import Counter

import cam

BEATS = {"rock": "scissors", "paper": "rock", "scissors": "paper"}
FINGERS = [(cam.INDEX_TIP, cam.INDEX_KNUCKLE), (cam.MIDDLE_TIP, cam.MIDDLE_KNUCKLE),
           (cam.RING_TIP, cam.RING_KNUCKLE), (cam.PINKY_TIP, cam.PINKY_KNUCKLE)]

player_score = 0
pi_score = 0


def count_fingers(hand):
    wrist = hand[cam.WRIST]
    up = 0
    for tip, knuckle in FINGERS:
        # TODO 1: A finger is up if its tip is farther from the wrist than its knuckle.
        #   math.dist(point_a, point_b) gives the distance between two points.
        #   If math.dist(hand[tip], wrist) > math.dist(hand[knuckle], wrist): add 1 to up
        pass
    return up


def read_move(hand):
    fingers = count_fingers(hand)
    if fingers == 0:
        return "rock"
    # TODO 2: 2 fingers = "scissors", 4 fingers = "paper"

    return None                        # not sure what that is


def winner(player, pi):
    # TODO 3: Who won?
    #   * the same move is a draw
    #   * BEATS[player] is the move that the player's move beats.
    #     If that's the Pi's move, the player wins. Otherwise the Pi wins.
    return "Draw!"


def show_words(words, seconds, color=cam.YELLOW, size=2.0):
    """Show live video with big words on it for a few seconds."""
    end = time.time() + seconds
    while time.time() < end:
        frame = cam.get_frame()
        cam.text(frame, words, 40, 180, color, size)
        cam.show(frame)


def watch_for_move(seconds):
    """Watch the hand for a moment and return the move seen most often."""
    seen = []
    end = time.time() + seconds
    while time.time() < end:
        frame = cam.get_frame()
        for hand in cam.find_hands(frame):
            cam.draw_hand(frame, hand)
            move = read_move(hand)
            if move is not None:
                seen.append(move)
        cam.text(frame, "SHOOT!", 40, 180, cam.YELLOW, 2.0)
        cam.show(frame)
    if not seen:
        return None
    return Counter(seen).most_common(1)[0][0]


while True:
    # Waiting: show the hand and what the Pi thinks it is
    frame = cam.get_frame()
    for hand in cam.find_hands(frame):
        cam.draw_hand(frame, hand)
        cam.text(frame, read_move(hand) or "?", 10, 60, cam.CYAN)
    cam.text(frame, f"You {player_score} - {pi_score} Pi     SPACE to play", 10, 10)
    cam.show(frame)

    if cam.key() != "space":
        continue

    for word in ["Rock...", "Paper...", "Scissors..."]:
        show_words(word, 0.7)

    pi_move = random.choice(["rock", "paper", "scissors"])
    player_move = watch_for_move(0.8)

    if player_move is None:
        show_words("No hand seen!", 2, cam.RED)
        continue

    result = winner(player_move, pi_move)
    if result == "You win!":
        player_score = player_score + 1
    elif result == "Pi wins!":
        pi_score = pi_score + 1

    end = time.time() + 3
    while time.time() < end:
        frame = cam.get_frame()
        cam.text(frame, f"You: {player_move}", 40, 100, cam.CYAN, 1.3)
        cam.text(frame, f"Pi:  {pi_move}", 40, 160, cam.PINK, 1.3)
        cam.text(frame, result, 40, 240, cam.YELLOW, 2.0)
        cam.show(frame)

# Level up ideas:
#   * First to 5 wins the match
#   * Draw a picture of the Pi's move instead of words
#   * Make the Pi cheat: it waits to see your move, then picks the winner
#   * Add "lizard" and "Spock" (look up the rules!)
