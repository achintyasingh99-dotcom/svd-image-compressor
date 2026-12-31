import io
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

import svd_engine

st.set_page_config(page_title="Pure-NumPy SVD Image Compressor", layout="wide")

st.title("Pure-NumPy SVD Image Compressor")
st.write(
    "Upload any image and drag the slider to see how **Truncated Singular Value Decomposition (SVD)** "
    "compresses it using only pure NumPy linear algebra."
)


@st.cache_data
def process_upload(file_bytes):
    """Load the image and compute SVD once per uploaded file."""
    img_array = svd_engine.load_image(io.BytesIO(file_bytes), max_size=800)
    svd_channels = svd_engine.compute_svd(img_array)
    S_avg, cumulative_energy = svd_engine.get_energy_curve(svd_channels)
    return img_array, svd_channels, S_avg, cumulative_energy


uploaded_file = st.file_uploader("Upload an image (JPG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is None:
    st.info("Upload a photo above to start compressing.")
    st.stop()

# Run the heavy SVD calculation once and cache the result
img_array, svd_channels, S_avg, cumulative_energy = process_upload(uploaded_file.getvalue())

max_k = len(S_avg)
if max_k < 2:
    st.error("Please upload an image that is at least 2x2 pixels.")
    st.stop()

# Interactive slider for rank k
k = st.slider(
    "Layers to keep (k singular values)",
    min_value=1,
    max_value=max_k,
    value=min(50, max_k),
)

# Instant reconstruction and quality metrics
compressed = svd_engine.reconstruct_image(svd_channels, k)
space_saved, mse, psnr = svd_engine.calculate_metrics(img_array, compressed, k)
energy_kept = cumulative_energy[k - 1]

# Metrics row
m1, m2, m3, m4 = st.columns(4)
m1.metric("Space Saved", f"{space_saved:.1f}%")
m2.metric("Energy Retained", f"{energy_kept:.2f}%")
m3.metric("PSNR (Quality)", "∞ dB" if psnr == float("inf") else f"{psnr:.2f} dB")
m4.metric("MSE (Error)", f"{mse:.1f}")

if space_saved < 0:
    st.warning(
        "Negative space saved: at this high k, storing U, S, and Vt actually uses more numbers "
        "than the original image matrix!"
    )

# Side-by-side image comparison
col1, col2 = st.columns(2)
with col1:
    st.image(
        img_array,
        caption=f"Original ({img_array.shape[1]} × {img_array.shape[0]})",
        width="stretch",
    )
with col2:
    st.image(
        compressed,
        caption=f"Compressed (k = {k} / {max_k})",
        width="stretch",
    )

# Download button for the compressed PNG
buf = io.BytesIO()
Image.fromarray(compressed).save(buf, format="PNG")
st.download_button(
    label=f"Download Compressed Image (k = {k})",
    data=buf.getvalue(),
    file_name=f"svd_compressed_k{k}.png",
    mime="image/png",
)

# Diagnostic plots with a live marker at the chosen k
st.subheader("Singular Value Diagnostics")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(S_avg, color="royalblue")
axes[0].axvline(k, color="crimson", linestyle="--", label=f"Current k = {k}")
axes[0].set_yscale("log")
axes[0].set_title("Singular Value Decay (Log Scale)")
axes[0].set_xlabel("Layer Index (k)")
axes[0].set_ylabel("Singular Value (log)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(cumulative_energy, color="seagreen")
axes[1].axvline(k, color="crimson", linestyle="--", label=f"Current k = {k}")
axes[1].axhline(99, color="gray", linestyle=":", label="99% Energy")
axes[1].set_title("Cumulative Energy Retained (%)")
axes[1].set_xlabel("Layers Kept (k)")
axes[1].set_ylabel("Energy Retained (%)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)