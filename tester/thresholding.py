"""
Adaptive Thresholding Module

Provides adaptive thresholding methods for images with varying illumination.
These are preprocessing steps that can be applied BEFORE using SIFT for
template matching or object detection.

Adaptive Gaussian Thresholding:
- Computes threshold for each pixel based on Gaussian-weighted neighborhood
- Handles varying lighting conditions across the image
- Ideal for document scanning, puzzle detection, text extraction
"""

import numpy as np
from scipy import ndimage
from typing import Tuple, Optional


def adaptive_gaussian_threshold(
    image: np.ndarray,
    block_size: int = 11,
    c: float = 2.0,
    sigma: Optional[float] = None
) -> np.ndarray:
    """
    Apply adaptive Gaussian thresholding for images with varying illumination.

    For each pixel, the threshold is computed as the Gaussian-weighted mean
    of a local neighborhood minus a constant C. This handles varying lighting
    conditions across the image.

    Formula: T(x,y) = Gaussian_weighted_mean(neighborhood) - C
             Binary(x,y) = 1 if Image(x,y) > T(x,y) else 0

    This is particularly useful for:
    - Document scanning
    - Sudoku puzzle detection
    - Text extraction
    - Any scene with uneven illumination

    Args:
        image: Grayscale image (H, W), values in [0, 1] or [0, 255]
        block_size: Size of the local neighborhood (must be odd, default 11)
        c: Constant subtracted from the weighted mean (default 2.0)
           Higher C = more pixels classified as foreground
        sigma: Gaussian sigma for weighting. If None, uses block_size/6
               (covers ~3 sigma in each direction)

    Returns:
        Binary image as float64 array with values 0.0 and 1.0
    """
    # Ensure block_size is odd
    if block_size % 2 == 0:
        block_size += 1

    # Convert to float and normalize if needed
    img = image.astype(np.float64)
    if img.max() > 1.0:
        img = img / 255.0
        c_normalized = c / 255.0
    else:
        c_normalized = c

    # Default sigma based on block_size
    if sigma is None:
        sigma = block_size / 6.0

    # Compute Gaussian-weighted local mean
    # This is the threshold for each pixel
    local_mean = ndimage.gaussian_filter(img, sigma=sigma, mode='reflect')

    # Apply threshold: pixel > (local_mean - C) => 1, else => 0
    binary = (img > (local_mean - c_normalized)).astype(np.float64)

    return binary


def adaptive_mean_threshold(
    image: np.ndarray,
    block_size: int = 11,
    c: float = 2.0
) -> np.ndarray:
    """
    Apply adaptive mean thresholding (box filter instead of Gaussian).

    Faster than Gaussian but may produce blockier results at edges.

    Args:
        image: Grayscale image (H, W)
        block_size: Size of the local neighborhood (must be odd)
        c: Constant subtracted from the mean

    Returns:
        Binary image as float64 array with values 0.0 and 1.0
    """
    if block_size % 2 == 0:
        block_size += 1

    img = image.astype(np.float64)
    if img.max() > 1.0:
        img = img / 255.0
        c_normalized = c / 255.0
    else:
        c_normalized = c

    # Compute local mean using uniform filter (box filter)
    local_mean = ndimage.uniform_filter(img, size=block_size, mode='reflect')

    binary = (img > (local_mean - c_normalized)).astype(np.float64)

    return binary


def otsu_threshold(image: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Apply Otsu's method for automatic global thresholding.

    Finds the optimal threshold that minimizes intra-class variance.
    Best for bimodal histograms (clear foreground/background separation).
    Not ideal for varying illumination - use adaptive methods instead.

    Args:
        image: Grayscale image (H, W)

    Returns:
        Tuple of (binary_image, optimal_threshold)
    """
    img = image.astype(np.float64)
    if img.max() > 1.0:
        img = img / 255.0

    # Compute histogram (256 bins)
    hist, bin_edges = np.histogram(img.flatten(), bins=256, range=(0, 1))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Total pixels
    total = img.size

    # Cumulative sums
    weight_bg = np.cumsum(hist)
    weight_fg = total - weight_bg

    # Cumulative means
    mean_bg_sum = np.cumsum(hist * bin_centers)
    total_mean = np.sum(hist * bin_centers)
    mean_fg_sum = total_mean - mean_bg_sum

    # Avoid division by zero
    weight_bg = np.where(weight_bg == 0, 1, weight_bg)
    weight_fg = np.where(weight_fg == 0, 1, weight_fg)

    mean_bg = mean_bg_sum / weight_bg
    mean_fg = mean_fg_sum / weight_fg

    # Between-class variance
    variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2

    # Find threshold that maximizes between-class variance
    optimal_idx = np.argmax(variance)
    optimal_threshold = bin_centers[optimal_idx]

    # Apply threshold
    binary = (img > optimal_threshold).astype(np.float64)

    return binary, float(optimal_threshold)


def preprocess_for_detection(
    image: np.ndarray,
    method: str = 'adaptive_gaussian',
    block_size: int = 11,
    c: float = 2.0,
    denoise_sigma: Optional[float] = None,
    invert: bool = False
) -> np.ndarray:
    """
    Complete preprocessing pipeline for object/puzzle detection.

    Combines grayscale conversion, optional denoising, and adaptive
    thresholding for robust detection under varying illumination.

    Args:
        image: Input image (grayscale or RGB)
        method: Thresholding method:
                - 'adaptive_gaussian': Gaussian-weighted local threshold (best quality)
                - 'adaptive_mean': Box filter local threshold (faster)
                - 'otsu': Global Otsu threshold (for uniform lighting)
                - 'none': No thresholding, just grayscale + normalize
        block_size: Local neighborhood size for adaptive methods
        c: Constant for adaptive methods
        denoise_sigma: Optional Gaussian blur before thresholding
        invert: If True, invert the binary result (swap foreground/background)

    Returns:
        Preprocessed image (binary if thresholding applied, else grayscale)
    """
    # Import from sift preprocessing
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from sift.preprocessing import to_grayscale, normalize, denoise

    # Convert to grayscale
    gray = to_grayscale(image)

    # Normalize
    gray = normalize(gray)

    # Optional denoising
    if denoise_sigma is not None and denoise_sigma > 0:
        gray = denoise(gray, denoise_sigma)

    # Apply thresholding
    if method == 'adaptive_gaussian':
        result = adaptive_gaussian_threshold(gray, block_size, c)
    elif method == 'adaptive_mean':
        result = adaptive_mean_threshold(gray, block_size, c)
    elif method == 'otsu':
        result, _ = otsu_threshold(gray)
    elif method == 'none':
        result = gray
    else:
        raise ValueError(f"Unknown thresholding method: {method}")

    # Optional inversion
    if invert:
        result = 1.0 - result

    return result
