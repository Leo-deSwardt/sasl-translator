#This program is use to capture the signs to letters to create a dataset for training.

#How to use:
#SPACE: start/stop held-sign capture, or record one moving sign
#N/P: next/previous sign    U: undo last saved image    Q: quit

import time
from collections import deque
import cv2
import numpy as np

import config
import motion


def image_count(folder):
    return len(list(folder.glob('*.jpg')))

def save_grid(frames, folder):
    folder.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.stem) for p in folder.glob('*.jpg') if p.stem.isdigit()]
    filename = folder / f'{max(numbers, default=-1) + 1:04d}.jpg'
    grid = motion.make(list(frames))
    if not cv2.imwrite(str(filename), grid):
        raise OSError(f'Could not save {filename}')
    return filename, grid


def thumbnail(grid):
    grey = cv2.cvtColor(grid, cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, (24, 24)).astype(np.float32)


def main():
    signs = config.load_signs()
    signer = config.SIGNER.strip().lower()
    if not signs or not signer:
        print('Set SIGNER and add signs to letters.txt / words.txt.')
        return

    camera = cv2.VideoCapture(config.CAMERA_INDEX)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not camera.isOpened():
        print('Cannot open camera. Check CAMERA_INDEX in config.py.')
        camera.release()
        return

    window_size = max(int(config.MOTION_SECONDS * 25), config.GRID ** 2)
    window = deque(maxlen=window_size)
    index = 0
    holding = False
    recording = False
    clip = []
    clip_start = 0.0
    frame_number = 0
    last_file = None
    last_thumb = {}  

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            size = min(config.ROI_SIZE, width, height)
            x, y = (width - size) // 2, (height - size) // 2
            crop = frame[y:y + size, x:x + size].copy()
            window.append(crop)
            frame_number += 1

            sign = signs[index]
            moving = config.is_moving(sign)
            folder = config.DATA_DIR / signer / sign
            count = image_count(folder)

            if recording:
                clip.append(crop)
                if time.monotonic() - clip_start >= config.MOTION_SECONDS:
                    last_file, _ = save_grid(clip, folder)
                    recording = False
                    clip = []
                    count += 1

            elif holding and len(window) == window_size:
                if frame_number % max(1, config.CAPTURE_EVERY) == 0:
                    grid = motion.make(list(window))
                    small = thumbnail(grid)
                    previous = last_thumb.get(sign)
                    difference = (float(np.abs(small - previous).mean())
                                  if previous is not None else float('inf'))
                    if difference >= config.CAPTURE_DIFFERENT:
                        last_file, _ = save_grid(window, folder)
                        last_thumb[sign] = small
                        count += 1

            active = holding or recording
            colour = (0, 0, 255) if active else (0, 255, 255)
            if count >= config.target_for(sign):
                colour = (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x + size, y + size), colour, 3)

            mode = 'MOVING' if moving else 'HELD'
            status = 'RECORDING' if active else 'SPACE to record'
            lines = [
                f'{sign.replace("_", " ")} ({mode})',
                f'{count} / {config.target_for(sign)}',
                status,
                'SPACE record | N/P change | U undo | Q quit',
            ]
            for line_number, line in enumerate(lines):
                cv2.putText(frame, line, (10, 30 + line_number * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (139, 0, 0), 2)
            cv2.imshow('SASL Capture', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key in (ord('n'), ord('p')):
                index = (index + (1 if key == ord('n') else -1)) % len(signs)
                holding = recording = False
                clip = []
                window.clear()
                last_file = None
            elif key == ord(' '):
                if moving:
                    if not recording:
                        recording = True
                        holding = False
                        clip = []
                        clip_start = time.monotonic()
                else:
                    holding = not holding
            elif key == ord('u') and last_file is not None:
                if last_file.exists():
                    last_file.unlink()
                    print('Undid:', last_file)
                    last_thumb.pop(sign, None)
                last_file = None
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print('\nCapture summary:')
    for sign in signs:
        have = image_count(config.DATA_DIR / signer / sign)
        print(f'{sign}: {have}/{config.target_for(sign)}')


if __name__ == '__main__':
    main()
