#This program loads Blender hand animations and displays fingerspelled words.

import re

import cv2
import numpy as np

import config
from gltf import Model, draw

frames = {}


# How much of the run-up into a sign to show, in seconds.
#
# The exported animations are around three seconds long and nearly all of that
# is the arm lifting into place. Playing the whole thing makes spelling one
# short word take the better part of a minute, and it keeps about seventy
# pictures per letter in memory, which is around fifty megabytes each. Half a
# second of approach reads as a hand snapping into the shape, which is what
# fingerspelling looks like anyway.
#
# Add APPROACH_SECONDS to config.py to change it.
APPROACH = getattr(config, "APPROACH_SECONDS", 0.5)


def find_model(sign):
    if not config.ASSETS_DIR.exists():
        return None

    exact = config.ASSETS_DIR / f"{sign}.glb"
    if exact.exists():
        return exact

    wanted = sign.replace("_", "").replace(" ", "").upper()
    for path in sorted(config.ASSETS_DIR.glob("*.glb")):
        name = path.stem
        for prefix in ("letter", "sign", "word"):
            if name.lower().startswith(prefix):
                name = name[len(prefix):].lstrip(" _-")
                break
        if name.replace("_", "").replace(" ", "").upper() == wanted:
            return path
    return None


def known_words():
    """The words list, or nothing if config does not provide one."""
    loader = getattr(config, "load_words", None)
    if loader is None:
        return set()
    try:
        return set(loader())
    except OSError:
        return set()


def take_number(name):
    """The number of a "Take 001.004" style animation, or None.

    These exports accumulate. Each file carries every take modelled before it,
    so X holds ten animations and only the last is X. Measured across the 23
    files, "Take 001" at 3.73 seconds appears in nine different ones, which is
    why three letters used to draw the same hand: picking the longest, or the
    one where the fingers move most, picks a leftover shared between files.
    """
    found = re.match(r"^Take\s*001(?:\.(\d+))?$", name.strip())
    if not found:
        return None
    return int(found.group(1)) if found.group(1) else 0


def pick_animation(model):
    """Which animation is this letter's own: the highest numbered take."""
    names = model.animation_names()
    numbered = [(take_number(n), i) for i, n in enumerate(names)
                if take_number(n) is not None and model.duration(i) >= 0.5]
    if numbered:
        return max(numbered)[1]
    return max(range(len(names)), key=model.duration)


# How much more the other hand has to move before it is believed.
#
# Both hands score similarly in a right handed model, because the figure's
# whole body shifts and carries the idle hand with it. A bare comparison picks
# whichever scored a fraction higher, which got A, B, K, L, M, N, O and Q
# wrong while fixing H. Only a clear difference means anything: a model
# signing with the other hand scores three to ten times higher on it, and one
# signing with the expected hand is within about a tenth either way.
OTHER_HAND_MARGIN = 1.5


def fingers_move(model, animation, points, steps=15):
    """How far this hand's fingers rearrange themselves, at most."""
    duration = model.duration(animation)
    if duration <= 0 or points is None or not np.any(points):
        return 0.0
    rest = handshape_at(model, animation, points, 0.0)
    moved = 0.0
    for i in range(2, steps - 1):
        moved = max(moved, float(np.abs(
            handshape_at(model, animation, points, duration * i / steps) - rest
        ).mean()))
    return moved


def pick_hand(model, animation, sign=None):
    """Which hand is signing, and the points belonging to it.

    Nine of these models sign with the left hand. Pointing the camera at the
    idle right one shows the figure's chest with nothing happening, which
    reads as a broken renderer rather than the camera looking the wrong way.

    Handedness is per file, not per character: D and I come from the same
    figure as H, R, S and T and sign with the other hand. So HAND_FOR names
    any the automatic choice reads wrongly, and wins when it does.
    """
    told = getattr(config, "HAND_FOR", {}).get(sign)
    if told in ("right", "left"):
        return told, getattr(model, told + "_hand", None)

    wanted = getattr(config, "SIGNING_HAND", "right")
    if wanted in ("right", "left"):
        return wanted, getattr(model, wanted + "_hand", None)

    here = getattr(model, "right_hand", None)
    there = getattr(model, "left_hand", None)

    if there is None or not np.any(there):
        return "right", here
    if here is None or not np.any(here):
        return "left", there

    if fingers_move(model, animation, there) > \
            fingers_move(model, animation, here) * OTHER_HAND_MARGIN:
        return "left", there

    return "right", here


def handshape_at(model, animation, focus, moment):
    points = model.points_at(animation, moment)
    if focus is not None and np.any(focus):
        points = points[focus]
    centred = points - points.mean(axis=0)
    size = float(np.abs(centred).mean())
    return centred / size if size > 0 else centred


def choose_pose(model, focus, steps=15, only=None):
    """Find the moment where the hand is furthest from its resting shape.

    Pass only=<index> to search inside one animation instead of all of them.
    """
    best = (None, 0.0, -1.0)
    for animation in range(len(model.animation_names())):
        if only is not None and animation != only:
            continue
        duration = model.duration(animation)
        if duration < 0.5:
            continue
        rest = handshape_at(model, animation, focus, 0.0)
        for i in range(2, steps - 1):
            moment = duration * i / steps
            change = float(np.abs(handshape_at(model, animation, focus, moment) - rest).mean())
            if change > best[2]:
                best = (animation, moment, change)
    return best


# How far from rest the hand has to be for the sign to count as happening.
#
# As a share of how far it gets at its furthest. Leaving rest is gradual, so
# LEAVING is low and only has to beat the stillness at the start; coming back
# is what has to be cut, so SIGNING is high enough that the fingers are still
# clearly making the shape.
LEAVING = 0.15
SIGNING = 0.6


def movement_span(model, animation, focus, steps=30):
    """The part of a moving sign that is the sign, as (start, stop).

    A held letter is one pose, so the moment the fingers are furthest from
    their resting arrangement is the whole of it. A movement is not: Z is the
    letter drawn in the air, and stopping at the furthest moment played 1.11
    seconds of a 4.17 second animation and cut the sign in half.

    These animations are all the same shape. The hand waits, lifts into the
    sign, makes it, and lowers back. Measured against the resting shape, Z
    rises from nothing at 0.14 seconds, holds between 0.84 and 0.95 from 0.97
    to 3.06, and is back down to 0.10 by the end; P does nothing at all for
    its first 0.81 seconds and is finished by 3.39 of 4.07.

    So the sign is the raised part of that curve, and this returns where it
    rises and where it comes back down. Measuring against the resting shape
    rather than the final one matters: Z is still falling at the last frame it
    has, so walking back from the end trimmed nothing and the whole return to
    rest played.
    """

    duration = model.duration(animation)

    if duration <= 0:
        return 0.0, duration

    moments = [duration * i / steps for i in range(steps + 1)]
    shapes = [handshape_at(model, animation, focus, t) for t in moments]

    rest = shapes[0]
    away = [float(np.abs(shape - rest).mean()) for shape in shapes]

    furthest = max(away)

    if furthest <= 0:
        return 0.0, duration

    start, stop = 0.0, duration

    # Where it first leaves rest, less a step, so the lift is not cut into.
    for i, far in enumerate(away):
        if far > furthest * LEAVING:
            start = moments[max(i - 1, 0)]
            break

    # The last moment the shape is still being made. Everything after it is
    # the hand relaxing and lowering, which is not part of the letter.
    for i in range(len(moments) - 1, -1, -1):
        if away[i] > furthest * SIGNING:
            stop = moments[i]
            break

    return (start, stop) if stop > start else (0.0, duration)


def load_letter(letter):
    if letter in frames:
        return frames[letter]

    path = find_model(letter)
    if path is None:
        print("No model for", letter)
        return []

    print("Loading", letter)
    model = Model(path)
    names = model.animation_names()
    if not names:
        print("No animation for", letter)
        return []

    # Which animation, before which hand, because which hand is signing can
    # only be judged on the animation that actually holds the sign.
    #
    # When config names an animation, search inside that one. Picking it
    # afterwards instead would throw away the moment chosen below and leave
    # the letter playing to the end of the file.
    if config.ANIMATION_NAME in names:
        only = names.index(config.ANIMATION_NAME)
    else:
        only = pick_animation(model)

    focus = None
    if config.FOCUS_ON_HAND:
        hand, focus = pick_hand(model, only, letter)

    animation, stop, _ = choose_pose(model, focus, only=only)

    if animation is None:
        if only is not None:
            animation = only
        else:
            animation = max(range(len(names)), key=model.duration)
        stop = model.duration(animation)

    duration = model.duration(animation)
    is_word = letter in known_words()
    begin = 0.0

    # A movement is the path, not a pose, so all of it between leaving rest
    # and coming back down plays. A held letter is one shape, so only the snap
    # into it is worth showing.
    if is_word:
        begin, stop = movement_span(model, animation, focus)

    chosen_moment = getattr(config, "SIGN_MOMENTS", {}).get(letter)
    if chosen_moment is not None:
        stop = duration * max(0.0, min(float(chosen_moment), 1.0))

    start = begin if is_word else max(0.0, stop - APPROACH)

    # A moment named in config wins, and the measured start gives way to it
    # rather than running past it and playing backwards.
    if stop <= start:
        start = 0.0

    # Ending exactly on stop. The moment chosen above used to be the one
    # frame never drawn, because the loop stopped a frame short of it.
    count = max(1, int((stop - start) * config.PLAYBACK_FPS))

    # A sign the model makes with its left hand is the mirror image of the
    # same sign made with the right, and everything on the recognising side is
    # right handed: capture mirrors the camera, and fliplr stays at 0 so that
    # a right hand is never confused with a left one. Showing a left handed
    # letter next to that teaches the mirror image of what the model expects,
    # so the picture is flipped rather than the hand swapped. Swapping the
    # hand cannot work: in these files the other hand hangs at the side and
    # barely moves, measured at 0.04 against 0.80.
    flip = hand == "left" and getattr(config, "MIRROR_LEFT_HANDED", False)

    pictures = []
    for i in range(count + 1):
        moment = start + (stop - start) * i / count
        points = model.points_at(animation, moment)
        picture = draw(points, model.triangles,
                       size=config.RENDER_SIZE, focus=focus)
        pictures.append(cv2.flip(picture, 1) if flip else picture)

    frames[letter] = pictures
    return pictures


def play_word(word):
    delay = max(1, int(1000 / config.PLAYBACK_FPS))
    hold = max(1, int(config.LETTER_PAUSE * 1000))

    for letter in word.upper():
        if letter == " ":
            cv2.waitKey(hold * 2)
            continue
        if not letter.isalpha():
            continue

        pictures = load_letter(letter)

        for picture in pictures:
            shown = picture.copy()
            cv2.putText(shown, letter, (15, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (255, 255, 255), 3)
            cv2.imshow("Signing", shown)
            if cv2.waitKey(delay) & 0xFF == ord("q"):
                return

        # Hold the finished pose. waitKey rather than sleep, so the window
        # carries on repainting instead of greying out while it waits.
        if pictures and cv2.waitKey(hold) & 0xFF == ord("q"):
            return


if __name__ == "__main__":
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        word = input("Word to sign (Enter to quit): ").strip()
        if not word:
            break
        play_word(word)
    cv2.destroyAllWindows()