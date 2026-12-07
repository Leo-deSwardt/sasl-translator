#Create and augment motion grids for SASL recognition.

import cv2
import numpy as np
import config


def make(frames, grid=None):
    grid = config.GRID if grid is None else grid
    if grid < 1 or not frames:
        raise ValueError("Provide frames and a grid size of at least 1")

    height, width = frames[0].shape[:2]
    cell_h, cell_w = height // grid, width // grid
    if cell_h == 0 or cell_w == 0:
        raise ValueError("Grid is larger than the input frames")

    canvas = np.zeros((cell_h * grid, cell_w * grid), dtype=np.uint8)
    count = grid * grid

    for i in range(count):
        index = round(i * (len(frames) - 1) / (count - 1)) if count > 1 else 0
        frame = frames[index]
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cell = cv2.resize(frame, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        row, col = divmod(i, grid)
        canvas[row * cell_h:(row + 1) * cell_h,
               col * cell_w:(col + 1) * cell_w] = cell

    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


def from_still(image, grid=None):
    grid = config.GRID if grid is None else grid
    jitter = config.STILL_JITTER * max(image.shape[:2])
    frames = []

    for _ in range(grid * grid):
        dx, dy = np.random.normal(0, jitter, 2)
        transform = np.float32([[1, 0, dx], [0, 1, dy]])
        frames.append(cv2.warpAffine(
            image, transform, (image.shape[1], image.shape[0]),
            borderMode=cv2.BORDER_REPLICATE))

    return make(frames, grid)


def cells_of(image, grid=None):
    grid = config.GRID if grid is None else grid
    if image.ndim == 3:
        image = image[:, :, 0]
    height, width = image.shape[:2]
    cell_h, cell_w = height // grid, width // grid

    return np.stack([
        image[r * cell_h:(r + 1) * cell_h,
              c * cell_w:(c + 1) * cell_w].astype(np.float32)
        for r in range(grid) for c in range(grid)
    ])


def augment_grid(image, degrees=0.0, scale=0.0, shift=0.0,
                 grid=None, rng=None):
    grid = config.GRID if grid is None else grid
    rng = np.random if rng is None else rng
    cells = cells_of(image, grid)
    height, width = cells.shape[1:]

    angle = rng.uniform(-degrees, degrees) if degrees else 0.0
    zoom = 1.0 + rng.uniform(-scale, scale) if scale else 1.0
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, zoom)
    if shift:
        transform[0, 2] += rng.uniform(-shift, shift) * width
        transform[1, 2] += rng.uniform(-shift, shift) * height

    canvas = np.zeros((height * grid, width * grid), dtype=np.uint8)
    for i, cell in enumerate(cells):
        moved = cv2.warpAffine(cell.astype(np.uint8), transform, (width, height),
                               borderMode=cv2.BORDER_REPLICATE)
        row, col = divmod(i, grid)
        canvas[row * height:(row + 1) * height,
               col * width:(col + 1) * width] = moved

    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


def spread(image, grid=None):
    return float(np.mean(np.std(cells_of(image, grid), axis=0)))


if __name__ == "__main__":
    sample = [np.full((600, 600, 3), i * 10, np.uint8) for i in range(25)]
    result = make(sample)
    assert result.shape == (600, 600, 3)
    assert augment_grid(result, degrees=10, scale=0.1, shift=0.05).shape == result.shape
    print("Motion grid test passed. Spread:", round(spread(result), 2))
