# VisionInspect 🔍

![tests](https://github.com/deepikareddybokuri-gif/visioninspect/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

**Automated visual quality inspection for manufacturing.** VisionInspect is a convolutional neural network (CNN) built in PyTorch that looks at an image of a metal surface and classifies it as **good**, or as having a **scratch**, **spot** (pit/dent) or **crack**, the kind of check that is done by human inspectors at the end of a production line today.

---

## Results

Test set: 360 images the model never saw during training (balanced across 4 classes).

**Test accuracy: 98.9%** with a model of only **24,036 parameters** (small enough for an edge device next to the camera).

| Class | Precision | Recall | F1 |
|---|---|---|---|
| good | 1.00 | 0.99 | 0.99 |
| scratch | 0.97 | 0.99 | 0.98 |
| spot | 1.00 | 1.00 | 1.00 |
| crack | 0.99 | 0.98 | 0.98 |

**Confusion matrix** (rows = true class, columns = predicted):

| | good | scratch | spot | crack |
|---|---|---|---|---|
| **good** | **89** | 1 | 0 | 0 |
| **scratch** | 0 | **89** | 0 | 1 |
| **spot** | 0 | 0 | **90** | 0 |
| **crack** | 0 | 2 | 0 | **88** |

**Key result for quality control:** not a single defective part was classified as *good* (0 missed defects). The 4 errors are 3 mix-ups between scratches and cracks (both thin lines) and 1 good part flagged for re-inspection.

The numbers are produced automatically by GitHub Actions on every push (see the latest *tests* run → summary).

---

## How it works

```
Image ──► Per-image normalisation ──► CNN (3 conv blocks) ──► avg + max pooling ──► class + confidence
           (removes lighting           16 → 32 → 64            (finds small defects
            differences)               channels                 anywhere in the image)
```

| File | What it does |
|---|---|
| `src/data.py` | Generates realistic brushed-metal images with randomised scratches, spots and cracks, or loads real images from `data/images/<class>/` |
| `src/model.py` | `DefectCNN`: Conv → BatchNorm → ReLU → MaxPool ×3, global average + max pooling, dropout, linear classifier |
| `src/train.py` | 70/15/15 stratified split, Adam + cosine learning-rate schedule, flip/rotation augmentation, best-on-validation checkpoint, full evaluation report |
| `src/predict.py` | Classifies a single image file → label, defect yes/no, confidence and per-class probabilities |
| `app.py` | Streamlit inspection station: upload a photo or generate a random part and see the verdict |
| `tests/` | Data, model and training-quality tests, run on every push with CPU PyTorch in GitHub Actions |

### Design decisions
- **Per-image normalisation:** parts differ in brightness and lighting. Standardising every image on its own makes the network look for *local anomalies*, not overall grey level.
- **Average + max pooling:** a defect covers only a few pixels. Average pooling alone dilutes that signal; max pooling keeps it, so even a small spot triggers a strong response. This was the key fix during development.
- **Augmentation:** random flips and 90° rotations, because a scratch is a scratch in any orientation.
- **Honest evaluation:** a separate validation set chooses the best epoch; the test set is only used once at the end.

---

## Data

By default VisionInspect generates synthetic surfaces (2,400 images, 64×64 grayscale): brushed-metal texture, uneven lighting, sensor noise, and defects with random size, angle, position and contrast. A simple pixel-based baseline (logistic regression) reaches only ~34% on this data, so the task genuinely needs a CNN.

To use real images (e.g. the NEU steel-surface defect dataset or photos from your own camera), place them in folders:

```
data/images/
├── good/      *.png
├── scratch/   *.png
└── ...        (any class names work)
```

`python -m src.train` then trains on them automatically.

---

## Run it

```bash
python -m venv venv
venv\Scripts\activate                                   # Windows (macOS/Linux: source venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m src.train            # train the CNN, writes models/ and reports/metrics.json
streamlit run app.py           # inspection app at http://localhost:8501
python -m pytest               # run the tests
```

```python
from src.predict import predict_image
predict_image("part_0042.png")
# {'label': 'scratch', 'is_defect': True, 'confidence': 0.98, 'probabilities': {...}}
```

## Tech stack
Python · PyTorch (CNN, BatchNorm, data augmentation) · NumPy · Pillow · scikit-learn (metrics) · Streamlit · pytest · GitHub Actions

## Next steps
- Train on the NEU surface-defect dataset (6 defect types, 200×200 images)
- Grad-CAM heatmaps to show *where* the defect is
- Export to ONNX for fast inference on an edge device

## Author
**Deepika Bokuri**, M.Sc. Data Science, KU Eichstätt-Ingolstadt · [GitHub](https://github.com/deepikareddybokuri-gif) · [LinkedIn](https://www.linkedin.com/in/deepika-bokuri-221523453)
