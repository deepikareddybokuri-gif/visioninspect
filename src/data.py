"""
data.py - images of metal surfaces, with and without defects.

Classes
    good     - clean brushed-metal surface
    scratch  - thin straight line (bright or dark)
    spot     - pit / dent: a small dark blob
    crack    - jagged dark line

Two data sources:
1. **Real images** (optional): put them in data/images/<class>/*.png|jpg, e.g. from
   the NEU surface-defect dataset or your own camera. Any class names work.
2. **Synthetic images** (default): generated here with NumPy, so the project runs
   anywhere in seconds. Lighting, texture, defect size, angle and contrast are
   randomised so the model has to learn the defect shape, not a fixed pattern.
"""

from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["good", "scratch", "spot", "crack"]
IMG_SIZE = 64
IMAGE_DIR = Path(__file__).resolve().parent.parent / "data" / "images"


def _surface(rng: np.random.Generator, size: int) -> np.ndarray:
    """Brushed metal: base grey + horizontal streaks + grain noise + uneven lighting."""
    base = rng.uniform(0.35, 0.65)
    streaks = rng.normal(0, rng.uniform(0.01, 0.04), size)[:, None] * np.ones((1, size))
    grain = rng.normal(0, rng.uniform(0.02, 0.05), (size, size))
    y, x = np.mgrid[0:size, 0:size] / size
    light = rng.uniform(-0.12, 0.12) * x + rng.uniform(-0.12, 0.12) * y
    img = base + streaks + grain + light
    if rng.random() < 0.5:             # random orientation of the brushing
        img = img.T
    return img


def _draw_line(img, rng, x0, y0, x1, y1, value, width=1):
    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    xs = np.linspace(x0, x1, n).round().astype(int)
    ys = np.linspace(y0, y1, n).round().astype(int)
    size = img.shape[0]
    for dx in range(width):
        ok = (xs + dx >= 0) & (xs + dx < size) & (ys >= 0) & (ys < size)
        img[ys[ok], xs[ok] + dx] += value


def _add_scratch(img, rng):
    size = img.shape[0]
    length = rng.uniform(18, 45)
    angle = rng.uniform(0, np.pi)
    cx, cy = rng.uniform(12, size - 12, 2)
    dx, dy = np.cos(angle) * length / 2, np.sin(angle) * length / 2
    value = rng.choice([-1, 1]) * rng.uniform(0.15, 0.35)
    _draw_line(img, rng, cx - dx, cy - dy, cx + dx, cy + dy, value, width=int(rng.integers(1, 3)))


def _add_spot(img, rng):
    size = img.shape[0]
    cx, cy = rng.uniform(10, size - 10, 2)
    rx, ry = rng.uniform(2.5, 6, 2)
    y, x = np.mgrid[0:size, 0:size]
    d = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
    img -= rng.uniform(0.15, 0.35) * np.exp(-d * 1.5)      # soft-edged dark blob


def _add_crack(img, rng):
    size = img.shape[0]
    x, y = rng.uniform(8, size - 8, 2)
    angle = rng.uniform(0, 2 * np.pi)
    value = -rng.uniform(0.18, 0.35)
    for _ in range(int(rng.integers(25, 45))):
        angle += rng.normal(0, 0.4)                        # jagged direction changes
        nx, ny = x + 1.5 * np.cos(angle), y + 1.5 * np.sin(angle)
        _draw_line(img, rng, x, y, nx, ny, value)
        x, y = np.clip(nx, 0, size - 1), np.clip(ny, 0, size - 1)
        if rng.random() < 0.06:                            # small side branch
            bx, by = x + rng.normal(0, 4), y + rng.normal(0, 4)
            _draw_line(img, rng, x, y, bx, by, value * 0.7)


DEFECTS = {"scratch": _add_scratch, "spot": _add_spot, "crack": _add_crack}


def make_image(label: str, rng: np.random.Generator, size: int = IMG_SIZE) -> np.ndarray:
    """Return one float32 image in [0, 1] with shape (size, size)."""
    img = _surface(rng, size)
    if label in DEFECTS:
        DEFECTS[label](img, rng)
    img += rng.normal(0, 0.015, img.shape)                 # camera sensor noise
    return np.clip(img, 0, 1).astype(np.float32)


def generate_dataset(n_per_class: int = 600, seed: int = 0, size: int = IMG_SIZE):
    """Return images (N, size, size) float32 and integer labels (N,)."""
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for label_id, label in enumerate(CLASSES):
        for _ in range(n_per_class):
            images.append(make_image(label, rng, size))
            labels.append(label_id)
    order = rng.permutation(len(labels))
    return np.stack(images)[order], np.array(labels)[order]


def load_image(path_or_file, size: int = IMG_SIZE) -> np.ndarray:
    """Load any image file as a grayscale float32 array in [0, 1]."""
    img = Image.open(path_or_file).convert("L").resize((size, size))
    return np.asarray(img, dtype=np.float32) / 255.0


def load_folder(folder: Path = IMAGE_DIR, size: int = IMG_SIZE):
    """Load real images from data/images/<class>/. Returns (images, labels, classes) or None."""
    if not folder.exists():
        return None
    classes = sorted(p.name for p in folder.iterdir() if p.is_dir())
    images, labels = [], []
    for label_id, name in enumerate(classes):
        for file in sorted((folder / name).iterdir()):
            if file.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                images.append(load_image(file, size))
                labels.append(label_id)
    if not images:
        return None
    return np.stack(images), np.array(labels), classes


def save_examples(path: Path, seed: int = 7) -> None:
    """Save a grid with 4 examples per class (handy for the README)."""
    rng = np.random.default_rng(seed)
    rows = [np.hstack([make_image(c, rng) for _ in range(4)]) for c in CLASSES]
    grid = (np.vstack(rows) * 255).astype(np.uint8)
    Image.fromarray(grid).resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.NEAREST).save(path)
