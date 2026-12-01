"""
app.py - Streamlit quality-inspection station.

Run:  streamlit run app.py
"""

import json
from pathlib import Path

import numpy as np
import streamlit as st

from src.data import CLASSES, make_image
from src.predict import predict_array, predict_image

st.set_page_config(page_title="VisionInspect", page_icon="🔍", layout="wide")
st.title("🔍 VisionInspect - Surface Defect Detection")
st.write("Upload a photo of a metal surface, or generate a random test part, and the CNN "
         "decides whether it is **good** or has a **scratch**, **spot** or **crack**.")

left, right = st.columns(2)
with left:
    upload = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "bmp"])
    st.write("or")
    kind = st.selectbox("Generate a test part", CLASSES)
    if st.button("Generate random part"):
        seed = int(np.random.default_rng().integers(1_000_000))
        st.session_state["image"] = make_image(kind, np.random.default_rng(seed))

image = None
if upload is not None:
    result = predict_image(upload)
    image = upload
elif "image" in st.session_state:
    result = predict_array(st.session_state["image"])
    image = st.session_state["image"]

if image is not None:
    with left:
        st.image(image, caption="Inspected part", width=256, clamp=True)
    with right:
        if result["is_defect"]:
            st.error(f"DEFECT: {result['label'].upper()}  ({result['confidence']:.0%} confidence)")
        else:
            st.success(f"GOOD PART  ({result['confidence']:.0%} confidence)")
        st.bar_chart(result["probabilities"])

metrics_file = Path(__file__).parent / "reports" / "metrics.json"
if metrics_file.exists():
    m = json.loads(metrics_file.read_text())
    st.subheader("Model performance on the test set")
    st.metric("Test accuracy", f"{m['test_accuracy']:.1%}")
    st.json(m["per_class"])
