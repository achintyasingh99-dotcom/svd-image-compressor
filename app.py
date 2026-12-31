import io
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

import svd_engine

st.set_page_config(
    page_title="Pure-NumPy SVD Image Compressor",
    page_icon="🖼️",
    layout="wide",
)


@st.cache_data
def process_upload(file_bytes):
    """Load the image and compute SVD once per uploaded file."""
    img_array = svd_engine.load_image(io.BytesIO(file_bytes), max_size=800)
    svd_channels = svd_engine.compute_svd(img_array)
    S_avg, cumulative_energy = svd_engine.get_energy_curve(svd_channels)
    return img_array, svd_channels, S_avg, cumulative_energy


# --- Sidebar Controls ---
with st.sidebar:
    st.header("Compression Controls")
    uploaded_file = st.file_uploader(
        "Upload an image (JPG or PNG)", type=["jpg", "jpeg", "png"]
    )

    mode = st.radio(
        "Control Mode",
        ["Manual Rank (k)", "Target Energy (%)"],
        help="Pick an exact number of layers (k) or let NumPy pick the minimum k for a target energy %.",
    )

# --- Main Header ---
st.title("Pure-NumPy SVD Image Compressor")
st.caption(
    "Truncated Singular Value Decomposition built from scratch with NumPy — zero ML libraries."
)

if uploaded_file is None:
    st.info("Upload a JPG or PNG image in the left sidebar to launch the compressor.")
    st.stop()

# Heavy SVD runs once and stays cached
img_array, svd_channels, S_avg, cumulative_energy = process_upload(
    uploaded_file.getvalue()
)
max_k = len(S_avg)

if max_k < 2:
    st.error("Please upload an image that is at least 2x2 pixels.")
    st.stop()

# Dynamic slider inside sidebar based on chosen mode
with st.sidebar:
    st.divider()
    if mode == "Manual Rank (k)":
        k = st.slider(
            "Layers to keep (k singular values)",
            min_value=1,
            max_value=max_k,
            value=min(50, max_k),
        )
    else:
        target_energy = st.slider(
            "Target Energy to Retain (%)",
            min_value=50.0,
            max_value=99.9,
            value=95.0,
            step=0.5,
        )
        # Find the smallest k whose cumulative energy reaches target_energy
        k = min(int(np.searchsorted(cumulative_energy, target_energy)) + 1, max_k)
        st.caption(f"Auto-selected **k = {k}** out of {max_k} layers.")

# Instant reconstruction and metrics
compressed = svd_engine.reconstruct_image(svd_channels, k)
space_saved, mse, psnr = svd_engine.calculate_metrics(img_array, compressed, k)
energy_kept = cumulative_energy[k - 1]

# Download buffer prepared for sidebar button
buf = io.BytesIO()
Image.fromarray(compressed).save(buf, format="PNG")
with st.sidebar:
    st.divider()
    st.download_button(
        label=f"Download Compressed PNG (k={k})",
        data=buf.getvalue(),
        file_name=f"svd_compressed_k{k}.png",
        mime="image/png",
        width="stretch",
    )

# --- Top Metrics Bar ---
m1, m2, m3, m4 = st.columns(4)
m1.metric("Space Saved", f"{space_saved:.1f}%")
m2.metric("Energy Retained", f"{energy_kept:.2f}%")
m3.metric("PSNR (Quality)", "∞ dB" if psnr == float("inf") else f"{psnr:.2f} dB")
m4.metric("MSE (Error)", f"{mse:.1f}")

if space_saved < 0:
    st.warning(
        f"Negative space saved at k = {k}: storing U, S, and Vt now takes more numbers than the original matrix."
    )

# --- Organized Tabs ---
tab_studio, tab_math, tab_guide = st.tabs(
    ["Compression Studio", "Math Diagnostics & Error Map", "How SVD Works"]
)

with tab_studio:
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

with tab_math:
    plt.style.use("dark_background")

    # 1. Singular Value Decay & Cumulative Energy
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#0B1120")

    for ax in axes:
        ax.set_facecolor("#111827")

    axes[0].plot(S_avg, color="#38BDF8", linewidth=2)
    axes[0].axvline(k, color="#F43F5E", linestyle="--", label=f"Current k = {k}")
    axes[0].set_yscale("log")
    axes[0].set_title("Singular Value Decay (Log Scale)")
    axes[0].set_xlabel("Layer Index (k)")
    axes[0].set_ylabel("Singular Value (log)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.2)

    axes[1].plot(cumulative_energy, color="#34D399", linewidth=2)
    axes[1].axvline(k, color="#F43F5E", linestyle="--", label=f"Current k = {k}")
    axes[1].axhline(99, color="#94A3B8", linestyle=":", label="99% Energy")
    axes[1].set_title("Cumulative Energy Retained (%)")
    axes[1].set_xlabel("Layers Kept (k)")
    axes[1].set_ylabel("Energy Retained (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.2)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # 2. Difference / Error Heatmap ("What did SVD throw away?")
    st.subheader("What Did SVD Discard? (Absolute Error Heatmap)")
    st.caption(
        "Dark areas match the original closely; bright areas show fine edges and textures lost at the current k."
    )
    error_map = np.mean(
        np.abs(img_array.astype(np.float64) - compressed.astype(np.float64)), axis=2
    )

    fig_err, ax_err = plt.subplots(figsize=(7, 4))
    fig_err.patch.set_facecolor("#0B1120")
    im = ax_err.imshow(error_map, cmap="inferno")
    ax_err.axis("off")
    cbar = fig_err.colorbar(im, ax=ax_err, fraction=0.046, pad=0.04)
    cbar.set_label("Mean Pixel Error (0–255)")
    plt.tight_layout()
    st.pyplot(fig_err)
    plt.close(fig_err)

with tab_guide:
    st.markdown(
        """
        ### Under the Hood
        Every RGB photo is 3 stacked grids of numbers (Red, Green, Blue). For each grid $A$ of size $h \\times w$,
        **Singular Value Decomposition** factors it into:

        $$A = U \\Sigma V^T$$

        * **$U$ and $V^T$** store the horizontal and vertical visual patterns.
        * **$\\Sigma$** holds the **singular values** ($\\sigma_1 \\ge \\sigma_2 \\ge \\dots$) — importance scores ranked from strongest to weakest.
        * **Truncated SVD** keeps only the top $k$ layers, reducing stored numbers per channel from $h \\times w$ down to $k(h + w + 1)$.

        **Note on Space Saved vs. PNG File Size:**
        *Space Saved (%)* measures **raw matrix compression** (how many numbers we drop before saving).
        The downloaded `.png` file runs its own lossless compression on top of pixels, so its file size in KB behaves differently from raw matrix rank reduction.
        """
    )