#!/usr/bin/env python3
"""
SIFT Custom Parameters Example

Demonstrates how to customize SIFT parameters for different use cases:
1. Real-time applications
2. Small object detection
3. Noisy images
4. High precision matching
5. Adaptive thresholding
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sift import SIFT, SIFTConfig


def create_test_image(size: int = 256, noise_level: float = 0.0) -> np.ndarray:
    """Create a test image with optional noise."""
    image = np.zeros((size, size), dtype=np.float64)
    y, x = np.ogrid[:size, :size]

    # Add blobs at different scales
    for i, (cx, cy, sigma) in enumerate([
        (size // 4, size // 4, 25),
        (3 * size // 4, size // 4, 12),
        (size // 2, size // 2, 18),
        (size // 4, 3 * size // 4, 8),
        (3 * size // 4, 3 * size // 4, 5),
    ]):
        image += 0.7 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))

    # Normalize
    image = (image - image.min()) / (image.max() - image.min() + 1e-10)

    # Add noise if requested
    if noise_level > 0:
        noise = np.random.randn(size, size) * noise_level
        image = np.clip(image + noise, 0, 1)

    return image


def example_default():
    """Default SIFT configuration."""
    print("\n--- Default Configuration ---")
    config = SIFTConfig()
    sift = SIFT(config)

    image = create_test_image()
    keypoints, descriptors = sift.detect_and_compute(image)

    print(f"Parameters:")
    print(f"  sigma_initial: {config.sigma_initial}")
    print(f"  scales_per_octave: {config.scales_per_octave}")
    print(f"  contrast_threshold: {config.contrast_threshold}")
    print(f"  edge_threshold: {config.edge_threshold}")
    print(f"Result: {len(keypoints)} keypoints detected")

    return len(keypoints)


def example_realtime():
    """Configuration optimized for real-time applications."""
    print("\n--- Real-time Configuration ---")
    config = SIFTConfig.for_realtime()
    sift = SIFT(config)

    image = create_test_image()
    keypoints, descriptors = sift.detect_and_compute(image)

    print(f"Parameters:")
    print(f"  scales_per_octave: {config.scales_per_octave}")
    print(f"  max_keypoints: {config.max_keypoints}")
    print(f"  upscale_first_octave: {config.upscale_first_octave}")
    print(f"Result: {len(keypoints)} keypoints (limited for speed)")

    return len(keypoints)


def example_small_objects():
    """Configuration for detecting small features."""
    print("\n--- Small Objects Configuration ---")
    config = SIFTConfig.for_small_objects()
    sift = SIFT(config)

    image = create_test_image()
    keypoints, descriptors = sift.detect_and_compute(image)

    print(f"Parameters:")
    print(f"  scales_per_octave: {config.scales_per_octave}")
    print(f"  sigma_initial: {config.sigma_initial}")
    print(f"  upscale_first_octave: {config.upscale_first_octave}")
    print(f"  contrast_threshold: {config.contrast_threshold}")
    print(f"Result: {len(keypoints)} keypoints (more fine-grained)")

    return len(keypoints)


def example_noisy():
    """Configuration for noisy images."""
    print("\n--- Noisy Image Configuration ---")

    # Create noisy image
    image = create_test_image(noise_level=0.15)

    # Default config on noisy image
    sift_default = SIFT()
    kp_default, _ = sift_default.detect_and_compute(image)
    print(f"Default config on noisy image: {len(kp_default)} keypoints")

    # Noisy image preset
    config = SIFTConfig.for_noisy_images()
    sift_noisy = SIFT(config)
    kp_noisy, _ = sift_noisy.detect_and_compute(image)

    print(f"Parameters for noisy preset:")
    print(f"  contrast_threshold: {config.contrast_threshold}")
    print(f"  sigma_initial: {config.sigma_initial}")
    print(f"  denoise_sigma: {config.denoise_sigma}")
    print(f"  adaptive_contrast: {config.adaptive_contrast}")
    print(f"Result: {len(kp_noisy)} keypoints (filtered noise)")

    return len(kp_noisy)


def example_high_precision():
    """Configuration for high precision matching."""
    print("\n--- High Precision Configuration ---")
    config = SIFTConfig.for_high_precision()
    sift = SIFT(config)

    image = create_test_image()
    keypoints, descriptors = sift.detect_and_compute(image)

    print(f"Parameters:")
    print(f"  scales_per_octave: {config.scales_per_octave}")
    print(f"  edge_threshold: {config.edge_threshold}")
    print(f"  contrast_threshold: {config.contrast_threshold}")
    print(f"Result: {len(keypoints)} keypoints (more reliable)")

    return len(keypoints)


def example_custom():
    """Completely custom configuration."""
    print("\n--- Custom Configuration ---")

    config = SIFTConfig(
        # Scale space
        sigma_initial=2.0,
        scales_per_octave=4,

        # Detection thresholds
        contrast_threshold=0.02,
        edge_threshold=12.0,
        adaptive_contrast=True,

        # Descriptor
        descriptor_window_size=16,
        descriptor_num_bins=8,
        descriptor_grid_size=4,

        # Orientation
        orientation_bins=36,
        orientation_peak_ratio=0.8,

        # Preprocessing
        denoise_sigma=0.3,

        # Performance
        max_keypoints=1000,
        upscale_first_octave=True
    )

    sift = SIFT(config)
    image = create_test_image()
    keypoints, descriptors = sift.detect_and_compute(image)

    print(f"Custom parameters applied")
    print(f"Result: {len(keypoints)} keypoints")
    print(f"Descriptor dimension: {config.descriptor_size}")

    return len(keypoints)


def example_parameter_effects():
    """Demonstrate effects of individual parameters."""
    print("\n--- Parameter Effects Comparison ---")

    image = create_test_image()

    # Baseline
    sift_baseline = SIFT()
    kp_baseline, _ = sift_baseline.detect_and_compute(image)
    print(f"\nBaseline: {len(kp_baseline)} keypoints")

    # Effect of contrast threshold
    print("\nEffect of contrast_threshold:")
    for threshold in [0.01, 0.03, 0.05, 0.10]:
        sift = SIFT(SIFTConfig(contrast_threshold=threshold))
        kp, _ = sift.detect_and_compute(image)
        print(f"  threshold={threshold}: {len(kp)} keypoints")

    # Effect of edge threshold
    print("\nEffect of edge_threshold:")
    for threshold in [5, 10, 15, 20]:
        sift = SIFT(SIFTConfig(edge_threshold=threshold))
        kp, _ = sift.detect_and_compute(image)
        print(f"  threshold={threshold}: {len(kp)} keypoints")

    # Effect of scales_per_octave
    print("\nEffect of scales_per_octave:")
    for scales in [2, 3, 4, 5]:
        sift = SIFT(SIFTConfig(scales_per_octave=scales))
        kp, _ = sift.detect_and_compute(image)
        print(f"  scales={scales}: {len(kp)} keypoints")


def main():
    print("=" * 60)
    print("SIFT Custom Parameters Example")
    print("=" * 60)

    example_default()
    example_realtime()
    example_small_objects()
    example_noisy()
    example_high_precision()
    example_custom()
    example_parameter_effects()

    print("\n" + "=" * 60)
    print("Example completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
