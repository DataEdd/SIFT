"""
SIFT Visualization Utilities

Provides functions for visualizing:
- Keypoints with scale circles and orientation arrows
- Matches between image pairs
- Scale-space and DoG pyramids
"""

import numpy as np
from typing import List, Optional, Tuple
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sift.config import Keypoint, Match


def draw_keypoints(
    image: np.ndarray,
    keypoints: List[Keypoint],
    color: Tuple[int, int, int] = (0, 255, 0),
    draw_scale: bool = True,
    draw_orientation: bool = True,
    thickness: int = 1
) -> np.ndarray:
    """
    Draw keypoints on an image.

    Each keypoint is drawn as:
    - A circle with radius proportional to scale
    - A line showing orientation direction

    Args:
        image: Input image (grayscale or color)
        keypoints: List of keypoints to draw
        color: RGB color for drawing (default green)
        draw_scale: If True, draw circles showing keypoint scale
        draw_orientation: If True, draw lines showing orientation
        thickness: Line thickness

    Returns:
        Image with keypoints drawn (RGB format)
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrow
    import matplotlib.colors as mcolors

    # Convert to RGB if grayscale
    if image.ndim == 2:
        output = np.stack([image] * 3, axis=-1)
    else:
        output = image.copy()

    # Ensure float in [0, 1] for matplotlib
    if output.max() > 1.0:
        output = output / 255.0

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(output)

    # Normalize color to [0, 1]
    color_norm = tuple(c / 255.0 for c in color)

    for kp in keypoints:
        x, y = kp.x, kp.y
        radius = kp.scale * 2  # Diameter = 2 * sigma

        if draw_scale:
            circle = Circle(
                (x, y),
                radius,
                fill=False,
                color=color_norm,
                linewidth=thickness
            )
            ax.add_patch(circle)

        if draw_orientation:
            # Draw line from center in direction of orientation
            dx = radius * np.cos(kp.orientation)
            dy = radius * np.sin(kp.orientation)
            ax.plot(
                [x, x + dx],
                [y, y + dy],
                color=color_norm,
                linewidth=thickness
            )

    ax.axis('off')
    ax.set_xlim(0, image.shape[1])
    ax.set_ylim(image.shape[0], 0)

    # Convert figure to image
    fig.canvas.draw()
    result = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)

    return result


def draw_matches(
    image1: np.ndarray,
    keypoints1: List[Keypoint],
    image2: np.ndarray,
    keypoints2: List[Keypoint],
    matches: List[Match],
    max_matches: Optional[int] = None,
    line_color: Optional[Tuple[int, int, int]] = None,
    keypoint_color: Tuple[int, int, int] = (0, 255, 0),
    line_thickness: int = 1
) -> np.ndarray:
    """
    Draw matches between two images.

    Creates a side-by-side visualization with lines connecting matched keypoints.

    Args:
        image1: First image
        keypoints1: Keypoints from first image
        image2: Second image
        keypoints2: Keypoints from second image
        matches: List of matches
        max_matches: Maximum number of matches to draw (None = all)
        line_color: Color for match lines (None = random colors)
        keypoint_color: Color for keypoint circles
        line_thickness: Thickness of match lines

    Returns:
        Combined image with matches drawn
    """
    import matplotlib.pyplot as plt

    # Convert to RGB if needed
    if image1.ndim == 2:
        img1 = np.stack([image1] * 3, axis=-1)
    else:
        img1 = image1.copy()

    if image2.ndim == 2:
        img2 = np.stack([image2] * 3, axis=-1)
    else:
        img2 = image2.copy()

    # Ensure float in [0, 1]
    if img1.max() > 1.0:
        img1 = img1 / 255.0
    if img2.max() > 1.0:
        img2 = img2 / 255.0

    # Get image dimensions
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    # Create combined image
    height = max(h1, h2)
    width = w1 + w2
    combined = np.zeros((height, width, 3))
    combined[:h1, :w1] = img1
    combined[:h2, w1:] = img2

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(16, 8))
    ax.imshow(combined)

    # Limit matches if needed
    if max_matches is not None and len(matches) > max_matches:
        # Sort by distance and take best
        sorted_matches = sorted(matches, key=lambda m: m.distance)
        matches = sorted_matches[:max_matches]

    # Draw matches
    np.random.seed(42)  # For reproducible colors
    for match in matches:
        kp1 = keypoints1[match.query_idx]
        kp2 = keypoints2[match.train_idx]

        x1, y1 = kp1.x, kp1.y
        x2, y2 = kp2.x + w1, kp2.y  # Offset for second image

        # Choose color
        if line_color is not None:
            color = tuple(c / 255.0 for c in line_color)
        else:
            color = np.random.rand(3)

        # Draw line
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=line_thickness)

        # Draw keypoint circles
        kp_color = tuple(c / 255.0 for c in keypoint_color)
        circle1 = plt.Circle((x1, y1), 3, color=kp_color, fill=True)
        circle2 = plt.Circle((x2, y2), 3, color=kp_color, fill=True)
        ax.add_patch(circle1)
        ax.add_patch(circle2)

    ax.axis('off')

    # Convert figure to image
    fig.canvas.draw()
    result = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)

    return result


def plot_scale_space(
    gaussian_pyramid: List[List[np.ndarray]],
    figsize: Tuple[int, int] = (16, 12)
) -> None:
    """
    Visualize the Gaussian scale-space pyramid.

    Shows all octaves and scales in a grid layout.

    Args:
        gaussian_pyramid: The Gaussian pyramid
        figsize: Figure size
    """
    import matplotlib.pyplot as plt

    num_octaves = len(gaussian_pyramid)
    num_scales = len(gaussian_pyramid[0])

    fig, axes = plt.subplots(
        num_octaves, num_scales,
        figsize=figsize
    )

    for octave_idx in range(num_octaves):
        for scale_idx in range(num_scales):
            ax = axes[octave_idx, scale_idx] if num_octaves > 1 else axes[scale_idx]

            img = gaussian_pyramid[octave_idx][scale_idx]
            ax.imshow(img, cmap='gray')
            ax.set_title(f'Oct {octave_idx}, Scale {scale_idx}')
            ax.axis('off')

    plt.tight_layout()
    plt.suptitle('Gaussian Scale Space Pyramid', y=1.02)
    plt.show()


def plot_dog_pyramid(
    dog_pyramid: List[List[np.ndarray]],
    figsize: Tuple[int, int] = (16, 12)
) -> None:
    """
    Visualize the Difference of Gaussians pyramid.

    Shows all octaves and DoG levels in a grid layout.

    Args:
        dog_pyramid: The DoG pyramid
        figsize: Figure size
    """
    import matplotlib.pyplot as plt

    num_octaves = len(dog_pyramid)
    num_dogs = len(dog_pyramid[0])

    fig, axes = plt.subplots(
        num_octaves, num_dogs,
        figsize=figsize
    )

    for octave_idx in range(num_octaves):
        for dog_idx in range(num_dogs):
            ax = axes[octave_idx, dog_idx] if num_octaves > 1 else axes[dog_idx]

            img = dog_pyramid[octave_idx][dog_idx]
            # Normalize for display
            vmin, vmax = img.min(), img.max()
            if vmax - vmin > 0:
                img_norm = (img - vmin) / (vmax - vmin)
            else:
                img_norm = img

            ax.imshow(img_norm, cmap='RdBu_r')
            ax.set_title(f'Oct {octave_idx}, DoG {dog_idx}')
            ax.axis('off')

    plt.tight_layout()
    plt.suptitle('Difference of Gaussians Pyramid', y=1.02)
    plt.show()


def save_keypoints_visualization(
    image: np.ndarray,
    keypoints: List[Keypoint],
    output_path: str,
    **kwargs
) -> None:
    """
    Draw keypoints on an image and save to file.

    Args:
        image: Input image
        keypoints: Keypoints to draw
        output_path: Path to save the visualization
        **kwargs: Additional arguments for draw_keypoints
    """
    from .io import save_image

    result = draw_keypoints(image, keypoints, **kwargs)
    save_image(result, output_path)


def save_matches_visualization(
    image1: np.ndarray,
    keypoints1: List[Keypoint],
    image2: np.ndarray,
    keypoints2: List[Keypoint],
    matches: List[Match],
    output_path: str,
    **kwargs
) -> None:
    """
    Draw matches between images and save to file.

    Args:
        image1: First image
        keypoints1: Keypoints from first image
        image2: Second image
        keypoints2: Keypoints from second image
        matches: List of matches
        output_path: Path to save the visualization
        **kwargs: Additional arguments for draw_matches
    """
    from .io import save_image

    result = draw_matches(
        image1, keypoints1,
        image2, keypoints2,
        matches, **kwargs
    )
    save_image(result, output_path)
