"""
SIFT Gaussian Scale-Space Module

Builds the Gaussian scale-space pyramid, which is the foundation of SIFT.
Each octave contains multiple scales (blur levels), and each octave
is half the resolution of the previous one.

The scale-space representation L(x, y, σ) is the convolution of the
input image with a variable-scale Gaussian:

    L(x, y, σ) = G(x, y, σ) * I(x, y)

where G is the Gaussian kernel with standard deviation σ.
"""

import numpy as np
from scipy import ndimage
from typing import List, Tuple
from .config import SIFTConfig
from .preprocessing import upscale_image, downscale_image


def gaussian_kernel_1d(sigma: float, size: int = None) -> np.ndarray:
    """
    Create a 1D Gaussian kernel.

    Using 1D kernels allows for separable filtering, which is more efficient:
    O(n*k) vs O(n*k^2) for 2D convolution.

    Args:
        sigma: Standard deviation of the Gaussian
        size: Kernel size. If None, uses ceil(6*sigma) to ensure 99.7% coverage

    Returns:
        1D Gaussian kernel (normalized to sum to 1)
    """
    if size is None:
        # Ensure kernel captures 99.7% of the distribution (3 sigma each side)
        size = int(np.ceil(sigma * 6))
        if size % 2 == 0:
            size += 1  # Ensure odd size for symmetry

    if size < 3:
        size = 3

    x = np.arange(size) - (size - 1) / 2
    kernel = np.exp(-x ** 2 / (2 * sigma ** 2))
    return kernel / kernel.sum()


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """
    Apply Gaussian blur using separable 1D convolutions.

    This is more efficient than 2D convolution:
    - 2D: O(H * W * K^2)
    - Separable: O(H * W * K * 2)

    Args:
        image: Input grayscale image (H, W)
        sigma: Standard deviation of Gaussian kernel

    Returns:
        Blurred image
    """
    if sigma < 0.01:
        return image.copy()

    # Use scipy's gaussian_filter which already uses separable filtering
    return ndimage.gaussian_filter(image, sigma=sigma, mode='reflect')


def compute_sigma_diff(target_sigma: float, current_sigma: float) -> float:
    """
    Compute the sigma needed to blur from current_sigma to target_sigma.

    Uses the property that Gaussian convolutions are additive in variance:
    σ_target² = σ_current² + σ_diff²

    Therefore:
    σ_diff = sqrt(σ_target² - σ_current²)

    Args:
        target_sigma: Desired sigma after blurring
        current_sigma: Current sigma of the image

    Returns:
        Sigma to apply for incremental blur
    """
    if target_sigma <= current_sigma:
        return 0.0
    return np.sqrt(target_sigma ** 2 - current_sigma ** 2)


def compute_scale_sigmas(
    sigma_initial: float,
    scales_per_octave: int
) -> np.ndarray:
    """
    Compute the sigma values for each scale level within an octave.

    The scales are spaced logarithmically with factor k = 2^(1/s)
    where s is scales_per_octave.

    We compute s+3 scales:
    - s scales for keypoint detection (need s+2 DoG images for extrema detection)
    - 3 extra scales to ensure we can detect keypoints across the full octave

    Args:
        sigma_initial: Base sigma (typically 1.6)
        scales_per_octave: Number of scale intervals per octave (typically 3)

    Returns:
        Array of sigma values for each scale level
    """
    # k = 2^(1/s) is the scale factor between adjacent levels
    k = 2 ** (1.0 / scales_per_octave)

    # Number of scale levels: s + 3
    # We need s+2 DoG images to have s extrema detection levels
    num_scales = scales_per_octave + 3

    sigmas = np.zeros(num_scales)
    sigmas[0] = sigma_initial

    for i in range(1, num_scales):
        sigmas[i] = sigma_initial * (k ** i)

    return sigmas


def build_gaussian_octave(
    image: np.ndarray,
    sigmas: np.ndarray,
    sigma_base: float
) -> List[np.ndarray]:
    """
    Build one octave of the Gaussian pyramid.

    Each image in the octave is the previous one blurred incrementally.
    This is more efficient than blurring from the original each time.

    Args:
        image: Input image for this octave (already at base sigma)
        sigmas: Array of target sigma values for this octave
        sigma_base: Current sigma of the input image

    Returns:
        List of blurred images for this octave
    """
    octave_images = [image]
    current_sigma = sigma_base

    for target_sigma in sigmas[1:]:
        # Compute incremental blur needed
        sigma_diff = compute_sigma_diff(target_sigma, current_sigma)

        if sigma_diff > 0:
            blurred = gaussian_blur(octave_images[-1], sigma_diff)
        else:
            blurred = octave_images[-1].copy()

        octave_images.append(blurred)
        current_sigma = target_sigma

    return octave_images


def build_gaussian_pyramid(
    image: np.ndarray,
    config: SIFTConfig
) -> Tuple[List[List[np.ndarray]], List[np.ndarray]]:
    """
    Build the complete Gaussian scale-space pyramid.

    The pyramid consists of multiple octaves, each containing multiple scales.
    Each octave is half the resolution of the previous one.

    The first octave can optionally be at double resolution (octave -1)
    to detect smaller features.

    Args:
        image: Preprocessed grayscale image in [0, 1] range
        config: SIFT configuration

    Returns:
        Tuple of:
        - gaussian_pyramid: List of octaves, each containing list of scale images
        - sigmas_per_octave: List of sigma arrays for each octave
    """
    height, width = image.shape
    num_octaves = config.compute_num_octaves(height, width)

    # Compute sigma values for scales within an octave
    scale_sigmas = compute_scale_sigmas(config.sigma_initial, config.scales_per_octave)

    gaussian_pyramid = []
    sigmas_per_octave = []

    # Handle octave -1 (upscaled image) if enabled
    if config.upscale_first_octave:
        # Double the image size
        base_image = upscale_image(image, factor=2)
        # The assumed sigma is halved due to upscaling
        assumed_sigma = config.sigma_min / 2.0
    else:
        base_image = image.copy()
        assumed_sigma = config.sigma_min

    # Initial blur to reach sigma_initial
    sigma_diff = compute_sigma_diff(config.sigma_initial, assumed_sigma)
    if sigma_diff > 0:
        base_image = gaussian_blur(base_image, sigma_diff)

    # Build each octave
    for octave_idx in range(num_octaves):
        if octave_idx == 0:
            octave_base = base_image
        else:
            # Get the image from 2 scales before the end of previous octave
            # This corresponds to 2*sigma_initial, which after downsampling
            # gives sigma_initial
            prev_octave = gaussian_pyramid[octave_idx - 1]
            octave_base = downscale_image(prev_octave[-3], factor=2)

        # Build Gaussian images for this octave
        octave_images = build_gaussian_octave(
            octave_base,
            scale_sigmas,
            sigma_base=config.sigma_initial
        )

        gaussian_pyramid.append(octave_images)
        sigmas_per_octave.append(scale_sigmas.copy())

    return gaussian_pyramid, sigmas_per_octave


def get_scale_at_octave(
    octave_idx: int,
    scale_idx: int,
    sigmas: np.ndarray,
    upscale_first_octave: bool
) -> float:
    """
    Get the absolute scale (sigma) for a given octave and scale index.

    The absolute sigma in the original image coordinates is:
    sigma_absolute = sigma_in_octave * 2^octave_idx

    If upscale_first_octave is True, octave 0 is actually at 2x resolution,
    so we need to adjust.

    Args:
        octave_idx: Octave index (0 is first octave)
        scale_idx: Scale index within the octave
        sigmas: Sigma values for scales within an octave
        upscale_first_octave: Whether the first octave is upscaled

    Returns:
        Absolute sigma value in original image coordinates
    """
    sigma_in_octave = sigmas[scale_idx]

    if upscale_first_octave:
        # Octave 0 is at 2x resolution, so divide by 2
        # Octave 1 is at 1x, octave 2 is at 0.5x, etc.
        return sigma_in_octave * (2 ** (octave_idx - 1))
    else:
        return sigma_in_octave * (2 ** octave_idx)
