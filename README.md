# svd-image-compressor
Pure-NumPy SVD Image Compressor web app built with Python and Streamlit
# Pure-NumPy SVD Image Compressor

An interactive image compression web application built from scratch using **Truncated Singular Value Decomposition (SVD)** in pure NumPy—no machine learning or computer vision libraries required.

🔗 **Live Demo:** [Launch App on Streamlit Cloud](https://YOUR-APP-NAME.streamlit.app)

---

## Overview

Digital images contain massive amounts of redundant visual information. This project decomposes each RGB color channel independently using pure linear algebra (`np.linalg.svd`) and rebuilds the image using only the top **k** most important rank-1 layers. Users can explore the exact trade-off between compression ratio, energy retention, and visual fidelity in real time.

## Key Features

* **Dual Compression Modes**
  * **Manual Rank (`k`):** Drag a slider to choose the exact number of singular values to retain.
  * **Target Energy (%):** Pick a desired information threshold (e.g., 95% or 99%) and let NumPy automatically compute the minimum `k` needed via binary search (`np.searchsorted`).
* **Instant Slider Updates (`@st.cache_data`):** Separates the heavy SVD factorization (`compute_svd`) from fast matrix reconstruction (`reconstruct_image`), running SVD only once per uploaded image.
* **Real-Time Quality & Storage Metrics:** Tracks **Space Saved (%)**, **Cumulative Energy Retained (%)**, **PSNR (dB)**, and **MSE**, with an automatic warning when `k` crosses the mathematical break-even point into negative compression.
* **Visual Diagnostics:**
  * Log-scale **Singular Value Decay** plot and **Cumulative Energy** curve with a live vertical marker at the selected `k`.
  * **Absolute Error Heatmap (`|Original - Compressed|`)** revealing which fine edges and textures SVD discards first.
* **Export Ready:** One-click download of the reconstructed compressed image as a PNG.

---

## How the Math Works

An RGB image of dimensions `h × w` is represented as three 2D pixel matrices (Red, Green, Blue). For each channel matrix **A**, Singular Value Decomposition factors it into:

> **A = U · Σ · Vᵀ**

* **U** and **Vᵀ** store orthonormal horizontal and vertical visual patterns.
* **Σ** holds the **singular values** (`σ₁ ≥ σ₂ ≥ ... ≥ σₙ ≥ 0`), ranking each layer's importance.
* **Truncated SVD** keeps only the first **k** components (`U[:, :k]`, `S[:k]`, `Vt[:k, :]`) to form the optimal rank-`k` approximation of the image.

| Metric | Formula / Meaning |
| :--- | :--- |
| **Original Values** | `3 × h × w` |
| **Compressed Values** | `3 × k × (h + w + 1)` |
| **Cumulative Energy** | Sum of top `k` squared singular values (`σᵢ²`) divided by total energy |
| **MSE** | Mean squared pixel difference between original and reconstructed images |
| **PSNR (dB)** | `10 · log₁₀(255² / MSE)` — values above **30 dB** are typically visually clean |

*Note on Space Saved vs. PNG Size:* **Space Saved (%)** measures raw matrix storage reduction before encoding. Downloaded `.png` files apply their own lossless compression on top of raw pixel grids, so disk size in KB differs from matrix rank reduction.

---

## Project Structure

```text
svd-image-compressor/
├── .streamlit/
│   └── config.toml      # Custom dark studio UI theme
├── svd_engine.py        # Pure-NumPy SVD math, reconstruction, metrics & energy curves
├── app.py               # Streamlit web interface, caching, plots & error heatmap
├── requirements.txt     # Cloud deployment dependencies
└── README.md            # Project documentation
```

## Tech Stack

* **Core Math:** Python, NumPy
* **Image Processing & Diagnostics:** Pillow (PIL), Matplotlib
* **Web App & Deployment:** Streamlit, Streamlit Community Cloud

---

## Run Locally

```bash
git clone [https://github.com/achintyasingh99-dotcom/svd-image-compressor.git](https://github.com/achintyasingh99-dotcom/svd-image-compressor.git)
cd svd-image-compressor
pip install -r requirements.txt
streamlit run app.py
```

To verify the math engine independently without launching the web UI:

```bash
python svd_engine.py
```

## Planned Improvements

* Built-in sample image toggle for instant one-click testing
* Grayscale vs. RGB comparison toggle

---

Built by **Achintya Singh**