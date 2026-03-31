"""
SIFT Difference of Gaussians (DoG) Module

The DoG is computed by subtracting adjacent Gaussian-blurred images:

    D(x, y, σ) = L(x, y, kσ) - L(x, y, σ)
              = (G(kσ) - G(σ)) * I

where k = 2^(1/s) and s is scales_per_octave.

The DoG is a close approximation to the scale-normalized Laplacian of Gaussian
(σ²∇²G), which is optimal for detecting blobs. The approximation error is
small when k is close to 1 (i.e., when scales_per_octave >= 2).

DoG advantages over LoG:
1. More efficient: simple subtraction vs. second derivative computation
2. Already computed: Gaussian images are built for the scale-space anyway
"""

import numpy as np
from typing import List, Tuple
from .config import SIFTConfig


def build_dog_octave(gaussian_octave: List[np.ndarray]) -> List[np.ndarray]:
    """
    Build DoG images for a single octave.

    Each DoG image is the difference between adjacent Gaussian images:
    DoG[i] = Gaussian[i+1] - Gaussian[i]

    If there are n Gaussian images, there will be n-1 DoG images.

    Args:
        gaussian_octave: List of Gaussian-blurred images for this octave

    Returns:
        List of DoG images
    """
    dog_octave = []

    for i in range(len(gaussian_octave) - 1):
        dog = gaussian_octave[i + 1] - gaussian_octave[i]
        dog_octave.append(dog)

    return dog_octave


def build_dog_pyramid(
    gaussian_pyramid: List[List[np.ndarray]]
) -> List[List[np.ndarray]]:
    """
    Build the complete DoG pyramid from the Gaussian pyramid.

    Args:
        gaussian_pyramid: List of octaves, each containing Gaussian-blurred images

    Returns:
        List of octaves, each containing DoG images
    """
    dog_pyramid = []

    for gaussian_octave in gaussian_pyramid:
        dog_octave = build_dog_octave(gaussian_octave)
        dog_pyramid.append(dog_octave)

    return dog_pyramid


def get_dog_value(
    dog_pyramid: List[List[np.ndarray]],
    octave_idx: int,
    scale_idx: int,
    y: int,
    x: int
) -> float:
    """
    Get the DoG value at a specific location.

    Args:
        dog_pyramid: The DoG pyramid
        octave_idx: Octave index
        scale_idx: Scale index within the octave
        y: Y coordinate
        x: X coordinate

    Returns:
        DoG value at the specified location
    """
    return dog_pyramid[octave_idx][scale_idx][y, x]


def get_dog_neighborhood(
    dog_pyramid: List[List[np.ndarray]],
    octave_idx: int,
    scale_idx: int,
    y: int,
    x: int,
    include_center: bool = True
) -> np.ndarray:
    """
    Get the 3x3x3 neighborhood around a point in the DoG pyramid.

    This is used for extrema detection - we need to compare a point
    with its 26 neighbors (8 in same scale, 9 above, 9 below).

    Args:
        dog_pyramid: The DoG pyramid
        octave_idx: Octave index
        scale_idx: Scale index (must be > 0 and < len(octave)-1)
        y: Y coordinate (must be > 0 and < height-1)
        x: X coordinate (must be > 0 and < width-1)
        include_center: Whether to include the center point

    Returns:
        Flattened array of 27 values (or 26 if include_center=False)
    """
    octave = dog_pyramid[octave_idx]
    neighborhood = []

    for s in range(scale_idx - 1, scale_idx + 2):
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if not include_center and s == scale_idx and dy == 0 and dx == 0:
                    continue
                neighborhood.append(octave[s][y + dy, x + dx])

    return np.array(neighborhood)


def compute_dog_stats(dog_pyramid: List[List[np.ndarray]]) -> dict:
    """
    Compute statistics about the DoG pyramid for debugging/analysis.

    Args:
        dog_pyramid: The DoG pyramid

    Returns:
        Dictionary with statistics for each octave
    """
    stats = {
        'num_octaves': len(dog_pyramid),
        'octaves': []
    }

    for octave_idx, octave in enumerate(dog_pyramid):
        octave_stats = {
            'num_scales': len(octave),
            'scales': []
        }

        for scale_idx, dog in enumerate(octave):
            scale_stats = {
                'shape': dog.shape,
                'min': float(np.min(dog)),
                'max': float(np.max(dog)),
                'mean': float(np.mean(dog)),
                'std': float(np.std(dog))
            }
            octave_stats['scales'].append(scale_stats)

        stats['octaves'].append(octave_stats)

    return stats
