"""
SIFT Orientation Assignment Module

Assigns one or more dominant orientations to each keypoint based on
local gradient directions. This provides rotation invariance - the
descriptor is computed relative to this orientation.

For each keypoint:
1. Compute gradient magnitude and orientation in a region around it
2. Build a weighted orientation histogram (36 bins = 10° each)
3. Find the dominant peak(s)
4. Create keypoints for each significant peak

A keypoint can have multiple orientations if there are multiple
significant peaks (within 80% of the maximum).
"""

import numpy as np
from typing import List, Tuple
from .config import SIFTConfig, Keypoint


def compute_gradients(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute gradient magnitude and orientation for an image.

    Uses central differences for gradient computation:
    dx = I(x+1, y) - I(x-1, y)
    dy = I(x, y+1) - I(x, y-1)

    Args:
        image: Grayscale image

    Returns:
        Tuple of (magnitude, orientation) arrays
        - magnitude: Gradient magnitude at each pixel
        - orientation: Gradient orientation in radians [0, 2π)
    """
    # Compute gradients using central differences
    # Pad to handle borders
    dx = np.zeros_like(image)
    dy = np.zeros_like(image)

    dx[:, 1:-1] = (image[:, 2:] - image[:, :-2]) / 2.0
    dy[1:-1, :] = (image[2:, :] - image[:-2, :]) / 2.0

    # Compute magnitude and orientation
    magnitude = np.sqrt(dx ** 2 + dy ** 2)
    orientation = np.arctan2(dy, dx)  # Returns [-π, π]

    # Convert to [0, 2π)
    orientation = np.mod(orientation, 2 * np.pi)

    return magnitude, orientation


def gaussian_weight(distance: float, sigma: float) -> float:
    """
    Compute Gaussian weight for a given distance.

    Args:
        distance: Distance from center
        sigma: Gaussian sigma

    Returns:
        Gaussian weight
    """
    return np.exp(-(distance ** 2) / (2 * sigma ** 2))


def build_orientation_histogram(
    magnitude: np.ndarray,
    orientation: np.ndarray,
    center_x: float,
    center_y: float,
    scale: float,
    num_bins: int = 36
) -> np.ndarray:
    """
    Build an orientation histogram for a keypoint region.

    The histogram is weighted by:
    1. Gradient magnitude
    2. Gaussian window centered on keypoint (σ = 1.5 * keypoint_scale)

    Args:
        magnitude: Gradient magnitude image
        orientation: Gradient orientation image
        center_x: Keypoint x coordinate
        center_y: Keypoint y coordinate
        scale: Keypoint scale (sigma)
        num_bins: Number of orientation bins (default 36 = 10° each)

    Returns:
        Orientation histogram (num_bins,)
    """
    height, width = magnitude.shape
    histogram = np.zeros(num_bins)

    # Window radius: 3 * 1.5 * sigma = 4.5 * sigma
    # This captures most of the relevant gradient information
    window_sigma = 1.5 * scale
    radius = int(np.round(3 * window_sigma))

    # Clamp center to valid range
    cx = int(np.round(center_x))
    cy = int(np.round(center_y))

    # Define sampling region
    y_min = max(0, cy - radius)
    y_max = min(height - 1, cy + radius)
    x_min = max(0, cx - radius)
    x_max = min(width - 1, cx + radius)

    # Bin width in radians
    bin_width = 2 * np.pi / num_bins

    for y in range(y_min, y_max + 1):
        for x in range(x_min, x_max + 1):
            # Distance from center
            dx = x - center_x
            dy = y - center_y
            distance = np.sqrt(dx ** 2 + dy ** 2)

            # Skip if outside circular window
            if distance > radius:
                continue

            # Gaussian weight
            weight = gaussian_weight(distance, window_sigma)

            # Get gradient info
            mag = magnitude[y, x]
            ori = orientation[y, x]

            # Weighted contribution
            contribution = weight * mag

            # Add to histogram with linear interpolation between bins
            bin_float = ori / bin_width
            bin_low = int(np.floor(bin_float)) % num_bins
            bin_high = (bin_low + 1) % num_bins
            frac = bin_float - np.floor(bin_float)

            histogram[bin_low] += contribution * (1 - frac)
            histogram[bin_high] += contribution * frac

    return histogram


def smooth_histogram(histogram: np.ndarray, iterations: int = 2) -> np.ndarray:
    """
    Smooth the orientation histogram to reduce noise.

    Uses a simple [1, 2, 1]/4 smoothing kernel.

    Args:
        histogram: Input histogram
        iterations: Number of smoothing iterations

    Returns:
        Smoothed histogram
    """
    smoothed = histogram.copy()

    for _ in range(iterations):
        temp = np.zeros_like(smoothed)
        num_bins = len(smoothed)

        for i in range(num_bins):
            prev_idx = (i - 1) % num_bins
            next_idx = (i + 1) % num_bins
            temp[i] = (smoothed[prev_idx] + 2 * smoothed[i] + smoothed[next_idx]) / 4.0

        smoothed = temp

    return smoothed


def find_orientation_peaks(
    histogram: np.ndarray,
    peak_ratio: float = 0.8
) -> List[float]:
    """
    Find dominant orientation peaks in the histogram.

    Returns orientations for:
    1. The maximum peak
    2. Any other peaks within peak_ratio of the maximum

    Each peak is refined to sub-bin accuracy using parabolic interpolation.

    Args:
        histogram: Smoothed orientation histogram
        peak_ratio: Threshold for secondary peaks (relative to max)

    Returns:
        List of dominant orientations in radians [0, 2π)
    """
    num_bins = len(histogram)
    bin_width = 2 * np.pi / num_bins
    max_value = histogram.max()
    threshold = max_value * peak_ratio

    orientations = []

    for i in range(num_bins):
        # Check if this is a local maximum
        prev_idx = (i - 1) % num_bins
        next_idx = (i + 1) % num_bins

        if histogram[i] > histogram[prev_idx] and histogram[i] > histogram[next_idx]:
            # Check if above threshold
            if histogram[i] >= threshold:
                # Parabolic interpolation for sub-bin accuracy
                # Fit parabola to (i-1, i, i+1) and find peak
                left = histogram[prev_idx]
                center = histogram[i]
                right = histogram[next_idx]

                # Peak offset from bin center
                # From solving d/dx(ax² + bx + c) = 0
                offset = 0.5 * (left - right) / (left - 2 * center + right + 1e-10)
                offset = np.clip(offset, -0.5, 0.5)

                # Convert to radians
                orientation = ((i + offset) * bin_width) % (2 * np.pi)
                orientations.append(orientation)

    return orientations


def assign_orientations(
    keypoints: List[Keypoint],
    gaussian_pyramid: List[List[np.ndarray]],
    config: SIFTConfig
) -> List[Keypoint]:
    """
    Assign orientations to keypoints.

    For each keypoint:
    1. Get the corresponding Gaussian image from the pyramid
    2. Compute gradient magnitude and orientation
    3. Build weighted orientation histogram
    4. Find dominant peak(s)
    5. Create keypoint(s) with assigned orientation(s)

    A single detected keypoint can result in multiple oriented keypoints
    if there are multiple significant orientation peaks.

    Args:
        keypoints: List of detected keypoints (without orientation)
        gaussian_pyramid: The Gaussian scale-space pyramid
        config: SIFT configuration

    Returns:
        List of keypoints with assigned orientations
    """
    oriented_keypoints = []

    # Precompute gradients for all Gaussian images
    gradient_cache = {}

    for kp in keypoints:
        octave_idx = kp.octave

        # Determine which scale image to use
        # Use the closest scale to the keypoint's scale
        octave = gaussian_pyramid[octave_idx]
        sigmas = np.array([config.sigma_initial * (2 ** (i / config.scales_per_octave))
                          for i in range(len(octave))])

        # Find closest scale
        if config.upscale_first_octave:
            kp_sigma_in_octave = kp.scale / (2 ** (octave_idx - 1))
        else:
            kp_sigma_in_octave = kp.scale / (2 ** octave_idx)

        scale_idx = np.argmin(np.abs(sigmas - kp_sigma_in_octave))
        scale_idx = np.clip(scale_idx, 0, len(octave) - 1)

        # Get or compute gradients
        cache_key = (octave_idx, scale_idx)
        if cache_key not in gradient_cache:
            gradient_cache[cache_key] = compute_gradients(octave[scale_idx])

        magnitude, orientation = gradient_cache[cache_key]

        # Convert keypoint coordinates to octave coordinates
        if config.upscale_first_octave:
            scale_factor = 2 ** (octave_idx - 1)
        else:
            scale_factor = 2 ** octave_idx

        local_x = kp.x / scale_factor
        local_y = kp.y / scale_factor
        local_scale = kp_sigma_in_octave

        # Check if keypoint is within valid region
        height, width = magnitude.shape
        if (local_x < 1 or local_x >= width - 1 or
            local_y < 1 or local_y >= height - 1):
            continue

        # Build orientation histogram
        histogram = build_orientation_histogram(
            magnitude, orientation,
            local_x, local_y, local_scale,
            config.orientation_bins
        )

        # Smooth histogram
        histogram = smooth_histogram(histogram)

        # Find peaks
        orientations = find_orientation_peaks(histogram, config.orientation_peak_ratio)

        # Create keypoint for each orientation
        for ori in orientations:
            oriented_kp = Keypoint(
                x=kp.x,
                y=kp.y,
                octave=kp.octave,
                scale=kp.scale,
                orientation=ori,
                response=kp.response
            )
            oriented_keypoints.append(oriented_kp)

    return oriented_keypoints
