import numpy as np
from PIL import Image


def load_image(image_source, max_size=800):
    """Open an image, force RGB mode, resize if too large, and return a NumPy array."""
    img = Image.open(image_source).convert("RGB")
    img.thumbnail((max_size, max_size))
    return np.array(img)


def compute_svd(image_array):
    """Run Pure-NumPy SVD once for each of the 3 RGB channels."""
    svd_channels = []
    for c in range(3):
        channel = image_array[:, :, c].astype(np.float64)
        U, S, Vt = np.linalg.svd(channel, full_matrices=False)
        svd_channels.append((U, S, Vt))
    return svd_channels


def reconstruct_image(svd_channels, k):
    """Rebuild the RGB image using only the top k singular values."""
    h = svd_channels[0][0].shape[0]
    w = svd_channels[0][2].shape[1]
    max_k = len(svd_channels[0][1])

    # Edge-case guard: keep k safely inside [1, max_k]
    k = max(1, min(int(k), max_k))

    compressed = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(3):
        U, S, Vt = svd_channels[c]
        rebuilt = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
        compressed[:, :, c] = np.clip(rebuilt, 0, 255).astype(np.uint8)

    return compressed


def calculate_metrics(original, compressed, k):
    """Calculate Space Saved (%), MSE, and PSNR (dB)."""
    h, w, channels = original.shape
    k = max(1, min(int(k), min(h, w)))

    original_numbers = h * w * channels
    compressed_numbers = channels * k * (h + w + 1)

    storage_percent = (compressed_numbers / original_numbers) * 100
    space_saved = 100 - storage_percent

    orig_f = original.astype(np.float64)
    comp_f = compressed.astype(np.float64)
    mse = np.mean((orig_f - comp_f) ** 2)

    if mse == 0:
        psnr = float("inf")
    else:
        psnr = 10 * np.log10((255.0 ** 2) / mse)

    return space_saved, mse, psnr


def get_energy_curve(svd_channels):
    """Return average singular values and cumulative energy (%) across RGB."""
    S_r = svd_channels[0][1]
    S_g = svd_channels[1][1]
    S_b = svd_channels[2][1]
    S_avg = (S_r + S_g + S_b) / 3.0

    energy_each = S_avg ** 2
    cumulative_energy = (np.cumsum(energy_each) / np.sum(energy_each)) * 100
    return S_avg, cumulative_energy


if __name__ == "__main__":
    # Quick self-test with a tiny random 100x80 RGB image
    dummy = np.random.randint(0, 256, size=(100, 80, 3), dtype=np.uint8)
    svd_data = compute_svd(dummy)
    out = reconstruct_image(svd_data, k=20)
    saved, mse, psnr = calculate_metrics(dummy, out, k=20)
    print("Self-test passed!")
    print(f"Output shape: {out.shape} | Space Saved: {saved:.1f}% | PSNR: {psnr:.2f} dB")