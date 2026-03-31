#!/usr/bin/env python3
"""
Basic SIFT Keypoint Detection Example

Demonstrates how to:
1. Load an image
2. Detect SIFT keypoints
3. Visualize the results
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from sift import SIFT, SIFTConfig
from utils.visualization import draw_keypoints
from utils.io import save_image


def create_test_image(size: int = 256) -> np.ndarray:
    """
    Create a test image with various features.

    The image contains:
    - Gaussian blobs at different scales
    - Corner patterns
    - Gradient regions
    """
    image = np.zeros((size, size), dtype=np.float64)

    # Add some Gaussian blobs at different scales
    y, x = np.ogrid[:size, :size]

    # Large blob
    cx1, cy1, sigma1 = size // 4, size // 4, 30
    image += np.exp(-((x - cx1) ** 2 + (y - cy1) ** 2) / (2 * sigma1 ** 2))

    # Medium blob
    cx2, cy2, sigma2 = 3 * size // 4, size // 4, 15
    image += 0.8 * np.exp(-((x - cx2) ** 2 + (y - cy2) ** 2) / (2 * sigma2 ** 2))

    # Small blob
    cx3, cy3, sigma3 = size // 2, 3 * size // 4, 8
    image += 0.6 * np.exp(-((x - cx3) ** 2 + (y - cy3) ** 2) / (2 * sigma3 ** 2))

    # Add a checkerboard pattern region (for corners)
    checker_size = 20
    for i in range(3):
        for j in range(3):
            if (i + j) % 2 == 0:
                x_start = size // 2 - 30 + i * checker_size
                y_start = size // 4 - 30 + j * checker_size
                image[y_start:y_start + checker_size, x_start:x_start + checker_size] += 0.5

    # Normalize to [0, 1]
    image = (image - image.min()) / (image.max() - image.min())

    return image


def main():
    print("=" * 60)
    print("SIFT Keypoint Detection Example")
    print("=" * 60)

    # Create or load test image
    print("\n1. Creating test image...")
    image = create_test_image(256)
    print(f"   Image shape: {image.shape}")

    # Initialize SIFT with default config
    print("\n2. Initializing SIFT detector...")
    sift = SIFT()
    print(f"   Configuration: sigma={sift.config.sigma_initial}, "
          f"contrast_threshold={sift.config.contrast_threshold}")

    # Detect keypoints and compute descriptors
    print("\n3. Detecting keypoints...")
    keypoints, descriptors = sift.detect_and_compute(image)
    print(f"   Detected {len(keypoints)} keypoints")
    print(f"   Descriptor shape: {descriptors.shape}")

    # Show some keypoint statistics
    if len(keypoints) > 0:
        scales = [kp.scale for kp in keypoints]
        responses = [kp.response for kp in keypoints]
        print(f"\n   Keypoint statistics:")
        print(f"   - Scale range: [{min(scales):.2f}, {max(scales):.2f}]")
        print(f"   - Response range: [{min(responses):.4f}, {max(responses):.4f}]")

    # Try with different configurations
    print("\n4. Testing different configurations...")

    # Real-time preset
    sift_fast = SIFT(SIFTConfig.for_realtime())
    kp_fast, _ = sift_fast.detect_and_compute(image)
    print(f"   Real-time preset: {len(kp_fast)} keypoints")

    # High precision preset
    sift_precise = SIFT(SIFTConfig.for_high_precision())
    kp_precise, _ = sift_precise.detect_and_compute(image)
    print(f"   High precision preset: {len(kp_precise)} keypoints")

    # Custom configuration
    custom_config = SIFTConfig(
        contrast_threshold=0.02,
        edge_threshold=15.0,
        scales_per_octave=4
    )
    sift_custom = SIFT(custom_config)
    kp_custom, _ = sift_custom.detect_and_compute(image)
    print(f"   Custom config: {len(kp_custom)} keypoints")

    # Save visualization if matplotlib is available
    try:
        print("\n5. Creating visualization...")
        vis_image = draw_keypoints(image, keypoints)
        output_path = "keypoints_output.png"
        save_image(vis_image, output_path)
        print(f"   Saved visualization to: {output_path}")
    except Exception as e:
        print(f"   Could not create visualization: {e}")

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
