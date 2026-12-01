"""Tests for the data generator, the CNN and training. Run: python -m pytest"""

import numpy as np
import torch

from src.data import CLASSES, generate_dataset, make_image
from src.model import DefectCNN, count_parameters
from src.train import train


def test_images_have_right_shape_and_range():
    rng = np.random.default_rng(0)
    for label in CLASSES:
        img = make_image(label, rng)
        assert img.shape == (64, 64)
        assert img.dtype == np.float32
        assert 0.0 <= img.min() and img.max() <= 1.0


def test_dataset_is_balanced_and_reproducible():
    X1, y1 = generate_dataset(n_per_class=20, seed=3)
    X2, y2 = generate_dataset(n_per_class=20, seed=3)
    assert X1.shape == (80, 64, 64)
    assert np.bincount(y1).tolist() == [20, 20, 20, 20]
    assert np.array_equal(X1, X2) and np.array_equal(y1, y2)


def test_model_output_shape():
    model = DefectCNN(num_classes=4)
    out = model(torch.randn(8, 1, 64, 64))
    assert out.shape == (8, 4)
    assert count_parameters(model) < 50_000      # small enough for edge devices


def test_cnn_learns_defects():
    X, y = generate_dataset(n_per_class=250, seed=1)
    metrics = train(X, y, epochs=10, save=False, verbose=False)
    assert metrics["test_accuracy"] > 0.8         # far above 25% random guessing
