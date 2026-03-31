"""
SIFT Preprocessing Module

Handles image preprocessing before SIFT algorithm:
1. Grayscale conversion (luminosity method)
2. Normalization to [0, 1] range
3. Optional denoising pre-blur

Note: The Gaussian blur for scale-space is NOT preprocessing -
it's part of the SIFT algorithm itself (see gaussian.py).
"""

import numpy as np
from scipy import ndimage
from typing import Union, Tuple


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert an image to grayscale using the luminosity method.

    Uses perceptually-weighted coefficients based on human vision:
    Gray = 0.2126 * R + 0.7152 * G + 0.0722 * B

    This matches the Rec. 709 standard used in HDTV and is more
    accurate than simple averaging.

    Args:
        image: Input image, can be:
               - Grayscale (H, W)
               - RGB (H, W, 3)
               - RGBA (H, W, 4) - alpha channel is ignored

    Returns:
        Grayscale image as 2D numpy array (H, W)
    """
    if image.ndim == 2:
        # Already grayscale
        return image.astype(np.float64)

    if image.ndim == 3:
        if image.shape[2] == 1:
            # Single channel
            return image[:, :, 0].astype(np.float64)
        elif image.shape[2] == 3:
            # RGB - use luminosity method
            weights = np.array([0.2126, 0.7152, 0.0722])
            return np.dot(image[..., :3], weights).astype(np.float64)
        elif image.shape[2] == 4:
            # RGBA - ignore alpha, use RGB
            weights = np.array([0.2126, 0.7152, 0.0722])
            return np.dot(image[..., :3], weights).astype(np.float64)

    raise ValueError(f"Unsupported image shape: {image.shape}")


def normalize(image: np.ndarray) -> np.ndarray:
    """
    Normalize image values to [0, 1] range.

    Handles various input formats:
    - uint8 [0, 255] -> float64 [0, 1]
    - uint16 [0, 65535] -> float64 [0, 1]
    - float [0, 255] -> float64 [0, 1]
    - float [0, 1] -> float64 [0, 1] (unchanged)

    Args:
        image: Input image as numpy array

    Returns:
        Normalized image as float64 array in [0, 1] range
    """
    image = image.astype(np.float64)

    # Determine the expected range based on max value
    max_val = image.max()

    if max_val <= 0:
        # Black image
        return np.zeros_like(image, dtype=np.float64)
    elif max_val <= 1.0:
        # Already in [0, 1] range
        return image
    elif max_val <= 255:
        # Likely [0, 255] range
        return image / 255.0
    elif max_val <= 65535:
        # Likely [0, 65535] range (16-bit)
        return image / 65535.0
    else:
        # Unknown range, normalize to max
        return image / max_val


def denoise(image: np.ndarray, sigma: float) -> np.ndarray:
    """
    Apply Gaussian blur for noise reduction.

    This is OPTIONAL preprocessing for noisy inputs, separate from
    the scale-space Gaussian blur which is part of the SIFT algorithm.

    Args:
        image: Grayscale image (H, W)
        sigma: Standard deviation of Gaussian kernel (typically 0.5-1.0)

    Returns:
        Denoised image
    """
    if sigma <= 0:
        return image

    return ndimage.gaussian_filter(image, sigma=sigma, mode='reflect')


def preprocess(
    image: np.ndarray,
    normalize_input: bool = True,
    denoise_sigma: float = None
) -> np.ndarray:
    """
    Complete preprocessing pipeline for SIFT.

    Pipeline:
    1. Convert to grayscale (if needed)
    2. Normalize to [0, 1] (if enabled)
    3. Optional denoising blur

    Args:
        image: Input image (grayscale or RGB/RGBA)
        normalize_input: Whether to normalize to [0, 1] range
        denoise_sigma: Optional Gaussian blur sigma for denoising
                      (None or 0 to disable)

    Returns:
        Preprocessed grayscale image as float64 array
    """
    # Step 1: Convert to grayscale
    gray = to_grayscale(image)

    # Step 2: Normalize if requested
    if normalize_input:
        gray = normalize(gray)

    # Step 3: Optional denoising
    if denoise_sigma is not None and denoise_sigma > 0:
        gray = denoise(gray, denoise_sigma)

    return gray


def compute_image_stats(image: np.ndarray) -> dict:
    """
    Compute image statistics for adaptive thresholding.

    Args:
        image: Preprocessed grayscale image in [0, 1] range

    Returns:
        Dictionary containing:
        - mean: Mean pixel value
        - std: Standard deviation
        - min: Minimum value
        - max: Maximum value
    """
    return {
        'mean': float(np.mean(image)),
        'std': float(np.std(image)),
        'min': float(np.min(image)),
        'max': float(np.max(image))
    }


def upscale_image(image: np.ndarray, factor: int = 2) -> np.ndarray:
    """
    Upscale image using bilinear interpolation.

    Used for octave -1 to detect smaller features.

    Args:
        image: Input grayscale image
        factor: Upscale factor (default 2)

    Returns:
        Upscaled image
    """
    from scipy import ndimage
    return ndimage.zoom(image, factor, order=1)  # order=1 = bilinear


def downscale_image(image: np.ndarray, factor: int = 2) -> np.ndarray:
    """
    Downscale image by subsampling.

    Used when moving to the next octave in the scale-space pyramid.

    Args:
        image: Input grayscale image
        factor: Downscale factor (default 2)

    Returns:
        Downscaled image
    """
    return image[::factor, ::factor]
