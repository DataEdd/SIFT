"""
SIFT Keypoint Detection Module

Detects keypoints in the DoG pyramid through:
1. Extrema detection: Find local maxima/minima in 3x3x3 neighborhood
2. Keypoint localization: Sub-pixel refinement using Taylor expansion
3. Contrast thresholding: Reject low-contrast keypoints
4. Edge thresholding: Reject edge-like responses using Hessian

The result is a set of stable, well-localized keypoints suitable
for matching.
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
from .config import SIFTConfig, Keypoint
from .gaussian import get_scale_at_octave


# Constants for keypoint localization
MAX_LOCALIZATION_ITERATIONS = 5
LOCALIZATION_CONVERGENCE_THRESHOLD = 0.5


def find_extrema_locations(
    dog_octave: List[np.ndarray],
    scale_idx: int
) -> List[Tuple[int, int]]:
    """
    Find potential extrema locations at a given scale.

    A point is a potential extremum if it's larger (or smaller) than
    all 26 neighbors in its 3x3x3 neighborhood.

    Args:
        dog_octave: DoG images for this octave
        scale_idx: Scale index (must be > 0 and < len(dog_octave)-1)

    Returns:
        List of (y, x) coordinates of potential extrema
    """
    current = dog_octave[scale_idx]
    below = dog_octave[scale_idx - 1]
    above = dog_octave[scale_idx + 1]

    height, width = current.shape
    extrema = []

    # Skip border pixels (need 3x3 neighborhood)
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            value = current[y, x]

            # Get 3x3 patches from all three scales
            patch_below = below[y-1:y+2, x-1:x+2]
            patch_current = current[y-1:y+2, x-1:x+2]
            patch_above = above[y-1:y+2, x-1:x+2]

            # Check if local maximum
            is_max = (
                value > patch_below.max() and
                value > patch_above.max() and
                value >= patch_current.max()  # >= because center is included
            )

            # Check if local minimum
            is_min = (
                value < patch_below.min() and
                value < patch_above.min() and
                value <= patch_current.min()
            )

            if is_max or is_min:
                extrema.append((y, x))

    return extrema


def compute_gradient(
    dog_octave: List[np.ndarray],
    scale_idx: int,
    y: int,
    x: int
) -> np.ndarray:
    """
    Compute the gradient of DoG at a point using central differences.

    Returns [dD/dx, dD/dy, dD/ds] where s is scale.

    Args:
        dog_octave: DoG images for this octave
        scale_idx: Scale index
        y: Y coordinate
        x: X coordinate

    Returns:
        3-element gradient vector
    """
    current = dog_octave[scale_idx]
    below = dog_octave[scale_idx - 1]
    above = dog_octave[scale_idx + 1]

    dx = (current[y, x + 1] - current[y, x - 1]) / 2.0
    dy = (current[y + 1, x] - current[y - 1, x]) / 2.0
    ds = (above[y, x] - below[y, x]) / 2.0

    return np.array([dx, dy, ds])


def compute_hessian(
    dog_octave: List[np.ndarray],
    scale_idx: int,
    y: int,
    x: int
) -> np.ndarray:
    """
    Compute the 3x3 Hessian matrix of DoG at a point.

    The Hessian contains second derivatives:
    [d²D/dx², d²D/dxdy, d²D/dxds]
    [d²D/dydx, d²D/dy², d²D/dyds]
    [d²D/dsdx, d²D/dsdy, d²D/ds²]

    Args:
        dog_octave: DoG images for this octave
        scale_idx: Scale index
        y: Y coordinate
        x: X coordinate

    Returns:
        3x3 Hessian matrix
    """
    current = dog_octave[scale_idx]
    below = dog_octave[scale_idx - 1]
    above = dog_octave[scale_idx + 1]

    center = current[y, x]

    # Second derivatives (diagonal elements)
    dxx = current[y, x + 1] + current[y, x - 1] - 2 * center
    dyy = current[y + 1, x] + current[y - 1, x] - 2 * center
    dss = above[y, x] + below[y, x] - 2 * center

    # Cross derivatives
    dxy = (current[y + 1, x + 1] - current[y + 1, x - 1] -
           current[y - 1, x + 1] + current[y - 1, x - 1]) / 4.0

    dxs = (above[y, x + 1] - above[y, x - 1] -
           below[y, x + 1] + below[y, x - 1]) / 4.0

    dys = (above[y + 1, x] - above[y - 1, x] -
           below[y + 1, x] + below[y - 1, x]) / 4.0

    return np.array([
        [dxx, dxy, dxs],
        [dxy, dyy, dys],
        [dxs, dys, dss]
    ])


def localize_keypoint(
    dog_octave: List[np.ndarray],
    scale_idx: int,
    y: int,
    x: int,
    contrast_threshold: float,
    edge_threshold: float
) -> Optional[Tuple[float, float, float, float]]:
    """
    Refine keypoint location to sub-pixel accuracy using Taylor expansion.

    The Taylor expansion of D(x) around the detected point is:
    D(x) ≈ D + (∂D/∂x)ᵀx + ½xᵀ(∂²D/∂x²)x

    Setting the derivative to zero and solving gives:
    x_offset = -(∂²D/∂x²)⁻¹(∂D/∂x)

    We iterate until convergence or reject if the offset is too large.

    Args:
        dog_octave: DoG images for this octave
        scale_idx: Initial scale index
        y: Initial Y coordinate
        x: Initial X coordinate
        contrast_threshold: Minimum |D(x)| for acceptance
        edge_threshold: Maximum edge response ratio

    Returns:
        (refined_x, refined_y, refined_scale_idx, response) or None if rejected
    """
    num_scales = len(dog_octave)
    height, width = dog_octave[0].shape

    # Iterative refinement
    for iteration in range(MAX_LOCALIZATION_ITERATIONS):
        # Check bounds
        if (scale_idx < 1 or scale_idx >= num_scales - 1 or
            y < 1 or y >= height - 1 or
            x < 1 or x >= width - 1):
            return None

        # Compute gradient and Hessian
        gradient = compute_gradient(dog_octave, scale_idx, y, x)
        hessian = compute_hessian(dog_octave, scale_idx, y, x)

        # Solve for offset: offset = -H⁻¹ * g
        try:
            offset = -np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            # Singular matrix, reject keypoint
            return None

        # Check if converged (offset < 0.5 in all dimensions)
        if np.all(np.abs(offset) < LOCALIZATION_CONVERGENCE_THRESHOLD):
            break

        # Update position (integer steps)
        x += int(np.round(offset[0]))
        y += int(np.round(offset[1]))
        scale_idx += int(np.round(offset[2]))

    else:
        # Did not converge
        return None

    # Check bounds after final iteration
    if (scale_idx < 1 or scale_idx >= num_scales - 1 or
        y < 1 or y >= height - 1 or
        x < 1 or x >= width - 1):
        return None

    # Compute the DoG value at the refined location
    # D(x̂) = D + ½ * (∂D/∂x)ᵀ * x̂
    dog_value = dog_octave[scale_idx][y, x]
    response = dog_value + 0.5 * np.dot(gradient, offset)

    # Contrast threshold check
    if abs(response) < contrast_threshold:
        return None

    # Edge threshold check using 2D Hessian (spatial only)
    # This filters out edge-like responses
    if not check_edge_response(dog_octave, scale_idx, y, x, edge_threshold):
        return None

    # Return refined coordinates
    refined_x = x + offset[0]
    refined_y = y + offset[1]
    refined_scale = scale_idx + offset[2]

    return (refined_x, refined_y, refined_scale, abs(response))


def check_edge_response(
    dog_octave: List[np.ndarray],
    scale_idx: int,
    y: int,
    x: int,
    edge_threshold: float
) -> bool:
    """
    Check if a keypoint has low edge response (is blob-like, not edge-like).

    Uses the ratio of principal curvatures from the 2D Hessian.
    For an edge, one curvature is large and one is small.
    For a corner/blob, both curvatures are similar.

    The check is:
    trace² / det < (r + 1)² / r

    where r is the edge_threshold (ratio of largest to smallest eigenvalue).

    Args:
        dog_octave: DoG images for this octave
        scale_idx: Scale index
        y: Y coordinate
        x: X coordinate
        edge_threshold: Maximum allowed ratio of principal curvatures

    Returns:
        True if the point passes the edge test (is blob-like)
    """
    current = dog_octave[scale_idx]
    center = current[y, x]

    # 2D Hessian (spatial only)
    dxx = current[y, x + 1] + current[y, x - 1] - 2 * center
    dyy = current[y + 1, x] + current[y - 1, x] - 2 * center
    dxy = (current[y + 1, x + 1] - current[y + 1, x - 1] -
           current[y - 1, x + 1] + current[y - 1, x - 1]) / 4.0

    trace = dxx + dyy
    det = dxx * dyy - dxy * dxy

    # Avoid division by zero
    if det <= 0:
        return False

    # Check edge response ratio
    # trace² / det = (λ1 + λ2)² / (λ1 * λ2)
    # For r = λ1/λ2, this equals (r + 1)² / r
    r = edge_threshold
    threshold = (r + 1) ** 2 / r

    return (trace ** 2 / det) < threshold


def detect_keypoints_in_octave(
    dog_octave: List[np.ndarray],
    gaussian_octave: List[np.ndarray],
    octave_idx: int,
    sigmas: np.ndarray,
    config: SIFTConfig,
    contrast_threshold: float
) -> List[Keypoint]:
    """
    Detect keypoints in a single octave.

    Args:
        dog_octave: DoG images for this octave
        gaussian_octave: Gaussian images for this octave (for orientation)
        octave_idx: Index of this octave
        sigmas: Sigma values for each scale
        config: SIFT configuration
        contrast_threshold: Contrast threshold (possibly adapted)

    Returns:
        List of detected keypoints
    """
    keypoints = []
    num_scales = len(dog_octave)

    # We can only find extrema in scales 1 to num_scales-2
    # (need neighbors above and below)
    for scale_idx in range(1, num_scales - 1):
        # Find candidate extrema
        candidates = find_extrema_locations(dog_octave, scale_idx)

        for y, x in candidates:
            # Localize and filter keypoint
            result = localize_keypoint(
                dog_octave,
                scale_idx,
                y, x,
                contrast_threshold,
                config.edge_threshold
            )

            if result is not None:
                refined_x, refined_y, refined_scale, response = result

                # Convert to original image coordinates
                # Account for octave resolution and optional upscaling
                if config.upscale_first_octave:
                    scale_factor = 2 ** (octave_idx - 1)
                else:
                    scale_factor = 2 ** octave_idx

                # Compute absolute sigma
                sigma_idx = int(np.round(refined_scale))
                sigma_idx = np.clip(sigma_idx, 0, len(sigmas) - 1)
                absolute_sigma = get_scale_at_octave(
                    octave_idx, sigma_idx, sigmas, config.upscale_first_octave
                )

                keypoint = Keypoint(
                    x=refined_x * scale_factor,
                    y=refined_y * scale_factor,
                    octave=octave_idx,
                    scale=absolute_sigma,
                    orientation=0.0,  # Will be set later
                    response=response
                )
                keypoints.append(keypoint)

    return keypoints


def detect_keypoints(
    dog_pyramid: List[List[np.ndarray]],
    gaussian_pyramid: List[List[np.ndarray]],
    sigmas_per_octave: List[np.ndarray],
    config: SIFTConfig,
    image_std: float = None
) -> List[Keypoint]:
    """
    Detect keypoints in the entire DoG pyramid.

    Args:
        dog_pyramid: The complete DoG pyramid
        gaussian_pyramid: The complete Gaussian pyramid
        sigmas_per_octave: Sigma values for each octave
        config: SIFT configuration
        image_std: Image standard deviation for adaptive thresholding

    Returns:
        List of detected keypoints (without orientation yet)
    """
    # Compute contrast threshold (possibly adaptive)
    if config.adaptive_contrast and image_std is not None:
        contrast_threshold = config.compute_adaptive_contrast_threshold(image_std)
    else:
        contrast_threshold = config.contrast_threshold

    all_keypoints = []

    for octave_idx in range(len(dog_pyramid)):
        octave_keypoints = detect_keypoints_in_octave(
            dog_pyramid[octave_idx],
            gaussian_pyramid[octave_idx],
            octave_idx,
            sigmas_per_octave[octave_idx],
            config,
            contrast_threshold
        )
        all_keypoints.extend(octave_keypoints)

    # Apply max_keypoints limit if specified
    if config.max_keypoints is not None and len(all_keypoints) > config.max_keypoints:
        # Sort by response (strongest first) and keep top N
        all_keypoints.sort(key=lambda kp: kp.response, reverse=True)
        all_keypoints = all_keypoints[:config.max_keypoints]

    return all_keypoints
