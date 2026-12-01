"""
predict.py - classify one surface image with the trained CNN.

Example:
    from src.predict import predict_image
    predict_image("my_part.png")
    # {'label': 'scratch', 'is_defect': True, 'confidence': 0.97, 'probabilities': {...}}
"""

from functools import lru_cache

import numpy as np
import torch

from src.data import load_image
from src.model import DefectCNN
from src.train import MODEL_PATH, to_tensor, train


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():          # first run: train and save a model
        train()
    bundle = torch.load(MODEL_PATH, map_location="cpu")
    model = DefectCNN(num_classes=len(bundle["classes"]))
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    return model, bundle["classes"]


@torch.no_grad()
def predict_array(image: np.ndarray) -> dict:
    """image: float array (64, 64) with values in [0, 1]."""
    model, classes = load_model()
    probs = torch.softmax(model(to_tensor(image[None])), dim=1)[0].numpy()
    best = int(probs.argmax())
    return {
        "label": classes[best],
        "is_defect": classes[best] != "good",
        "confidence": round(float(probs[best]), 3),
        "probabilities": {c: round(float(p), 3) for c, p in zip(classes, probs)},
    }


def predict_image(path_or_file) -> dict:
    return predict_array(load_image(path_or_file))
