"""
SIFT Descriptor Generation Module

Generates the 128-dimensional SIFT descriptor for each keypoint.

The descriptor captures local image structure in a way that is:
- Invariant to rotation (by aligning to keypoint orientation)
- Robust to illumination changes (by normalizing and clipping)
- Distinctive (high-dimensional representation)

Descriptor construction:
1. Sample a 16x16 region around the keypoint (rotated to orientation)
2. Divide into 4x4 grid of cells (each 4x4 pixels)
3. Compute 8-bin orientation histogram for each cell
4. Concatenate: 4x4x8 = 128 dimensions
5. Normalize, clip at 0.2, re-normalize for illumination invariance
"""

import numpy as np
from typing import List, Tuple
from .config import SIFTConfig, Keypoint
from .orientation import compute_gradients


def rotate_point(x: float, y: float, angle: float) -> Tuple[float, float]:
    """
    Rotate a point around the origin by a given angle.

    Args:
        x: X coordinate
        y: Y coordinate
        angle: Rotation angle in radians (counterclockwise)

    Returns:
        (rotated_x, rotated_y)
    """
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    return (x * cos_a - y * sin_a, x * sin_a + y * cos_a)


def compute_descriptor(
    keypoint: Keypoint,
    gaussian_image: np.ndarray,
    magnitude: np.ndarray,
    orientation: np.ndarray,
    config: SIFTConfig
) -> np.ndarray:
    """
    Compute the SIFT descriptor for a single keypoint.

    The descriptor is computed by:
    1. Sampling gradients in a rotated region around the keypoint
    2. Dividing into a grid of cells
    3. Computing weighted orientation histograms for each cell
    4. Normalizing for illumination invariance

    Args:
        keypoint: The keypoint to describe
        gaussian_image: Gaussian-blurred image at keypoint's scale
        magnitude: Gradient magnitude image
        orientation: Gradient orientation image
        config: SIFT configuration

    Returns:
        128-dimensional descriptor (or size based on config)
    """
    height, width = gaussian_image.shape
    window_size = config.descriptor_window_size
    grid_size = config.descriptor_grid_size
    num_bins = config.descriptor_num_bins
    clip_threshold = config.descriptor_clip_threshold

    # Cell size in pixels
    cell_size = window_size / grid_size

    # Initialize descriptor histogram grid
    descriptor = np.zeros((grid_size, grid_size, num_bins))

    # Keypoint properties
    kp_x = keypoint.x
    kp_y = keypoint.y
    kp_ori = keypoint.orientation
    kp_scale = keypoint.scale

    # Rotation for alignment
    cos_ori = np.cos(kp_ori)
    sin_ori = np.sin(kp_ori)

    # Gaussian window sigma (half the window size)
    weight_sigma = window_size / 2.0

    # Sampling radius (in pixels, accounting for rotation)
    # Add sqrt(2) factor for diagonal
    radius = int(np.round(window_size * np.sqrt(2) / 2))

    # Bin width in radians
    bin_width = 2 * np.pi / num_bins

    # Sample points around keypoint
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            # Rotate sample point to align with keypoint orientation
            # This makes the descriptor rotation-invariant
            rot_x = dx * cos_ori + dy * sin_ori
            rot_y = -dx * sin_ori + dy * cos_ori

            # Check if within window
            if abs(rot_x) > window_size / 2 or abs(rot_y) > window_size / 2:
                continue

            # Sample coordinates in image
            sample_x = int(np.round(kp_x + dx))
            sample_y = int(np.round(kp_y + dy))

            # Check bounds
            if sample_x < 0 or sample_x >= width or sample_y < 0 or sample_y >= height:
                continue

            # Get gradient at this point
            mag = magnitude[sample_y, sample_x]
            ori = orientation[sample_y, sample_x]

            # Rotate gradient orientation relative to keypoint orientation
            # This provides rotation invariance
            rel_ori = (ori - kp_ori) % (2 * np.pi)

            # Gaussian weight based on distance from keypoint
            weight = np.exp(-(rot_x ** 2 + rot_y ** 2) / (2 * weight_sigma ** 2))

            # Determine which cell this sample belongs to
            # Convert rotated coordinates to cell indices
            # Center of window is at (window_size/2, window_size/2) in window coords
            cell_x = (rot_x + window_size / 2) / cell_size
            cell_y = (rot_y + window_size / 2) / cell_size

            # Trilinear interpolation: distribute contribution to nearby cells and bins
            # This improves robustness to small position changes

            # Cell indices
            cell_x_low = int(np.floor(cell_x - 0.5))
            cell_y_low = int(np.floor(cell_y - 0.5))
            cell_x_frac = cell_x - 0.5 - cell_x_low
            cell_y_frac = cell_y - 0.5 - cell_y_low

            # Bin indices
            bin_float = rel_ori / bin_width
            bin_low = int(np.floor(bin_float)) % num_bins
            bin_frac = bin_float - np.floor(bin_float)

            # Contribution magnitude
            contribution = weight * mag

            # Distribute to 8 neighboring histogram cells (2x2x2 interpolation)
            for cx_offset in range(2):
                for cy_offset in range(2):
                    cx = cell_x_low + cx_offset
                    cy = cell_y_low + cy_offset

                    # Check cell bounds
                    if cx < 0 or cx >= grid_size or cy < 0 or cy >= grid_size:
                        continue

                    # Cell interpolation weight
                    cx_weight = (1 - cell_x_frac) if cx_offset == 0 else cell_x_frac
                    cy_weight = (1 - cell_y_frac) if cy_offset == 0 else cell_y_frac
                    cell_weight = cx_weight * cy_weight

                    # Distribute to adjacent bins
                    for b_offset in range(2):
                        b = (bin_low + b_offset) % num_bins
                        b_weight = (1 - bin_frac) if b_offset == 0 else bin_frac

                        descriptor[cy, cx, b] += contribution * cell_weight * b_weight

    # Flatten descriptor
    descriptor = descriptor.flatten()

    # Normalize
    norm = np.linalg.norm(descriptor)
    if norm > 1e-10:
        descriptor = descriptor / norm

    # Clip values at threshold (reduces influence of large gradients)
    descriptor = np.clip(descriptor, 0, clip_threshold)

    # Re-normalize after clipping
    norm = np.linalg.norm(descriptor)
    if norm > 1e-10:
        descriptor = descriptor / norm

    return descriptor


def compute_descriptors(
    keypoints: List[Keypoint],
    gaussian_pyramid: List[List[np.ndarray]],
    config: SIFTConfig
) -> np.ndarray:
    """
    Compute SIFT descriptors for all keypoints.

    Args:
        keypoints: List of keypoints with orientations assigned
        gaussian_pyramid: The Gaussian scale-space pyramid
        config: SIFT configuration

    Returns:
        Array of descriptors, shape (num_keypoints, descriptor_size)
    """
    if len(keypoints) == 0:
        return np.zeros((0, config.descriptor_size))

    descriptors = []

    # Cache gradients for efficiency
    gradient_cache = {}

    for kp in keypoints:
        octave_idx = kp.octave

        # Determine which scale image to use
        octave = gaussian_pyramid[octave_idx]
        sigmas = np.array([config.sigma_initial * (2 ** (i / config.scales_per_octave))
                          for i in range(len(octave))])

        # Find closest scale
        if config.upscale_first_octave:
            kp_sigma_in_octave = kp.scale / (2 ** (octave_idx - 1))
            scale_factor = 2 ** (octave_idx - 1)
        else:
            kp_sigma_in_octave = kp.scale / (2 ** octave_idx)
            scale_factor = 2 ** octave_idx

        scale_idx = np.argmin(np.abs(sigmas - kp_sigma_in_octave))
        scale_idx = np.clip(scale_idx, 0, len(octave) - 1)

        # Get or compute gradients
        cache_key = (octave_idx, scale_idx)
        if cache_key not in gradient_cache:
            gradient_cache[cache_key] = compute_gradients(octave[scale_idx])

        magnitude, orientation = gradient_cache[cache_key]

        # Create a keypoint in octave coordinates
        local_kp = Keypoint(
            x=kp.x / scale_factor,
            y=kp.y / scale_factor,
            octave=kp.octave,
            scale=kp_sigma_in_octave,
            orientation=kp.orientation,
            response=kp.response
        )

        # Compute descriptor
        desc = compute_descriptor(
            local_kp,
            octave[scale_idx],
            magnitude,
            orientation,
            config
        )
        descriptors.append(desc)

    return np.array(descriptors)
