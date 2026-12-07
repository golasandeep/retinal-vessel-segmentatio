from pathlib import Path
from model import AttentionUNet
from huggingface_hub import hf_hub_download
import streamlit as st
import torch
import numpy as np
import io

from PIL import Image

st.set_page_config(
    page_title="Retinal Vessel Segmentation",
    page_icon="👁️",
    layout="wide"
)

st.title("Retinal Blood Vessel Segmentation")
st.write("Deep learning-based retinal blood vessel extraction using Attention U-Net.")

st.info(
    "Research prototype only. This application segments visible "
    "retinal vessels and does not diagnose eye diseases."
)

DEVICE = torch.device("cpu")
MODEL_REPO = "sandyboyML/retinal-vessel-attention-unet"
MODEL_FILENAME = "attention_inference.pth"

# --------------------------------
# IMAGE PREPROCESSING
# --------------------------------

def preprocess_image(image):

    rgb = np.array(image.convert("RGB")).astype(np.float32)

    gray = (
        0.299 * rgb[..., 0]
        + 0.587 * rgb[..., 1]
        + 0.114 * rgb[..., 2]
    ) / 255.0

    return rgb.astype(np.uint8), gray.astype(np.float32)


# --------------------------------
# FULL IMAGE PREDICTION
# --------------------------------

@torch.no_grad()
def predict_full(model, gray, patch=64, stride=32, batch=64):

    h, w = gray.shape

    H = patch + int(np.ceil(max(h - patch, 0) / stride)) * stride
    W = patch + int(np.ceil(max(w - patch, 0) / stride)) * stride

    padded = np.pad(
        gray,
        ((0, H - h), (0, W - w)),
        mode="reflect"
    )

    coords = [
        (y, x)
        for y in range(0, H - patch + 1, stride)
        for x in range(0, W - patch + 1, stride)
    ]

    acc = np.zeros((H, W), dtype=np.float32)
    cnt = np.zeros((H, W), dtype=np.float32)

    for k in range(0, len(coords), batch):

        chunk = coords[k:k + batch]

        patches = np.stack([
            padded[y:y+patch, x:x+patch]
            for y, x in chunk
        ])

        xb = torch.from_numpy(
            patches[:, None]
        ).float().to(DEVICE)

        predictions = torch.sigmoid(model(xb))
        predictions = predictions.cpu().numpy()[:, 0]

        for (y, x), prediction in zip(chunk, predictions):
            acc[y:y+patch, x:x+patch] += prediction
            cnt[y:y+patch, x:x+patch] += 1

    return (acc / cnt)[:h, :w]


@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILENAME,
        repo_type="model"
    )

    model = AttentionUNet().to(DEVICE)

    weights = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(weights)
    model.eval()

    return model

st.sidebar.header("Model Settings")

threshold = st.sidebar.slider(
    "Segmentation Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05
)

st.sidebar.write("Model: Attention U-Net")
st.sidebar.write("Patch size: 64 × 64")
st.sidebar.write("Stride: 32")

uploaded_file = st.file_uploader(
    "Upload a retinal fundus image",
    type=["png", "jpg", "jpeg", "tif", "tiff"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    if image.width < 64 or image.height < 64:
        st.error("Please upload an image at least 64 × 64 pixels.")
        st.stop()

    rgb, gray = preprocess_image(image)

    st.subheader("Original Retinal Image")
    st.image(rgb, caption="Uploaded retinal image", use_container_width=True)

    if st.button("Generate Segmentation", type="primary"):

        with st.spinner("Loading model and processing image..."):
            model = load_model()
            probability = predict_full(model, gray)
            prediction = probability >= threshold

            binary_mask = (prediction * 255).astype(np.uint8)

            overlay = rgb.copy()
            overlay[prediction] = (
                0.5 * overlay[prediction]
                + 0.5 * np.array([0, 255, 0])
            ).astype(np.uint8)

        st.success("Segmentation completed!")

        st.subheader("Segmentation Results")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.image(rgb, caption="Original Image", use_container_width=True)

        with col2:
            st.image(binary_mask, caption="Predicted Vessel Mask",
                     clamp=True, use_container_width=True)

        with col3:
            st.image(overlay, caption="Vessel Overlay", use_container_width=True)

        st.subheader("Download Results")

        mask_image = Image.fromarray(binary_mask)
        overlay_image = Image.fromarray(overlay)

        mask_buffer = io.BytesIO()
        mask_image.save(mask_buffer, format="PNG")

        overlay_buffer = io.BytesIO()
        overlay_image.save(overlay_buffer, format="PNG")

        col1, col2 = st.columns(2)

        with col1:
            st.download_button(
                "Download Vessel Mask",
                data=mask_buffer.getvalue(),
                file_name="vessel_mask.png",
                mime="image/png"
            )

        with col2:
            st.download_button(
                "Download Overlay",
                data=overlay_buffer.getvalue(),
                file_name="vessel_overlay.png",
                mime="image/png"
            )

        st.caption(
            "Predictions are experimental and may be inaccurate "
            "on images from cameras or datasets different from DRIVE."
        )

else:
    st.warning("Upload a retinal fundus image to begin segmentation.")
