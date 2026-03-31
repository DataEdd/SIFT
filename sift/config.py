"""
SIFT Configuration Module

Provides a dataclass-based configuration system for all SIFT algorithm parameters.
All parameters can be customized for different use cases.
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class SIFTConfig:
    """
    Configuration for the SIFT algorithm.

    All parameters have sensible defaults based on Lowe's original paper.
    Adjust based on your specific use case using the parameter guide below.

    Scale-Space Parameters:
        sigma_initial: Base sigma for Gaussian blur (default 1.6)
                      Lower (1.0-1.4): More fine details, more noise sensitivity
                      Higher (1.8-2.0): Smoother, may miss fine features

        sigma_min: Assumed blur level of input image (default 0.5)
                   Typically 0.5 for digital cameras

        num_octaves: Number of octaves in scale space (default: auto-computed)
                     Auto formula: floor(log2(min(width, height))) - 3
                     Set manually to limit computation on large images

        scales_per_octave: Number of scale samples per octave (default 3)
                          2: Faster, coarser scale sampling
                          3: Standard (Lowe's recommendation)
                          4-5: More keypoints at intermediate scales

    Keypoint Detection Thresholds:
        contrast_threshold: Minimum |D(x)| for keypoint acceptance (default 0.03)
                           Lower (0.01-0.02): More keypoints, includes weaker ones
                           Higher (0.04-0.06): Fewer, only strong keypoints

        edge_threshold: Maximum ratio of principal curvatures (default 10.0)
                       Lower (5-7): Stricter, rejects more edge-like points
                       Higher (12-20): Lenient, keeps some edge features

        adaptive_contrast: If True, adjust contrast_threshold based on image
                          statistics (default False)

        max_keypoints: Limit total keypoints by keeping strongest N (default None)
                      Useful for performance and reducing false matches

    Descriptor Parameters:
        descriptor_window_size: Size of sampling region around keypoint (default 16)
        descriptor_num_bins: Orientation histogram bins per cell (default 8)
        descriptor_grid_size: Grid divisions (4 = 4x4 grid) (default 4)
        descriptor_clip_threshold: Normalization clipping threshold (default 0.2)
                                  Lower: More discriminative, less lighting robust
                                  Higher: More lighting invariant, less unique

    Orientation Parameters:
        orientation_bins: Number of orientation histogram bins (default 36)
        orientation_peak_ratio: Threshold for secondary peaks (default 0.8)
                               Lower: More orientations per keypoint
                               Higher: Single dominant orientation only

    Preprocessing:
        normalize_input: Normalize image to [0, 1] range (default True)
        denoise_sigma: Optional pre-blur sigma for noisy images (default None)
                      Typical values: 0.5-1.0 for noisy inputs

    Performance:
        upscale_first_octave: Double image size for octave -1 (default True)
                             Detects smaller features but slower
    """

    # Scale-space parameters
    sigma_initial: float = 1.6
    sigma_min: float = 0.5
    num_octaves: Optional[int] = None
    scales_per_octave: int = 3

    # Keypoint detection thresholds
    contrast_threshold: float = 0.03
    edge_threshold: float = 10.0
    adaptive_contrast: bool = False
    max_keypoints: Optional[int] = None

    # Descriptor parameters
    descriptor_window_size: int = 16
    descriptor_num_bins: int = 8
    descriptor_grid_size: int = 4
    descriptor_clip_threshold: float = 0.2

    # Orientation parameters
    orientation_bins: int = 36
    orientation_peak_ratio: float = 0.8

    # Preprocessing
    normalize_input: bool = True
    denoise_sigma: Optional[float] = None

    # Performance
    upscale_first_octave: bool = True

    def __post_init__(self):
        """Validate configuration parameters."""
        self._validate()

    def _validate(self):
        """Validate all configuration parameters."""
        if self.sigma_initial <= 0:
            raise ValueError("sigma_initial must be positive")
        if self.sigma_min < 0:
            raise ValueError("sigma_min must be non-negative")
        if self.num_octaves is not None and self.num_octaves < 1:
            raise ValueError("num_octaves must be at least 1")
        if self.scales_per_octave < 1:
            raise ValueError("scales_per_octave must be at least 1")
        if self.contrast_threshold < 0:
            raise ValueError("contrast_threshold must be non-negative")
        if self.edge_threshold <= 0:
            raise ValueError("edge_threshold must be positive")
        if self.max_keypoints is not None and self.max_keypoints < 1:
            raise ValueError("max_keypoints must be at least 1")
        if self.descriptor_window_size < 4:
            raise ValueError("descriptor_window_size must be at least 4")
        if self.descriptor_num_bins < 1:
            raise ValueError("descriptor_num_bins must be at least 1")
        if self.descriptor_grid_size < 1:
            raise ValueError("descriptor_grid_size must be at least 1")
        if not 0 < self.descriptor_clip_threshold < 1:
            raise ValueError("descriptor_clip_threshold must be between 0 and 1")
        if self.orientation_bins < 1:
            raise ValueError("orientation_bins must be at least 1")
        if not 0 < self.orientation_peak_ratio <= 1:
            raise ValueError("orientation_peak_ratio must be between 0 and 1")
        if self.denoise_sigma is not None and self.denoise_sigma <= 0:
            raise ValueError("denoise_sigma must be positive when specified")

    def compute_num_octaves(self, image_height: int, image_width: int) -> int:
        """
        Compute the number of octaves based on image dimensions.

        Formula: floor(log2(min(width, height))) - 3
        This ensures the smallest octave is at least 8x8 pixels.

        Args:
            image_height: Height of the input image
            image_width: Width of the input image

        Returns:
            Number of octaves to use
        """
        if self.num_octaves is not None:
            return self.num_octaves

        min_dim = min(image_height, image_width)
        if self.upscale_first_octave:
            min_dim *= 2

        # Ensure at least 8x8 at smallest octave
        num_octaves = int(np.floor(np.log2(min_dim))) - 3
        return max(1, num_octaves)

    def compute_adaptive_contrast_threshold(self, image_std: float) -> float:
        """
        Compute adaptive contrast threshold based on image statistics.

        Args:
            image_std: Standard deviation of the normalized image

        Returns:
            Adjusted contrast threshold
        """
        if not self.adaptive_contrast:
            return self.contrast_threshold

        # Reference: well-exposed natural image with std ≈ 0.18
        reference_std = 0.18
        adaptive_threshold = self.contrast_threshold * (image_std / reference_std)

        # Clamp to reasonable range
        return float(np.clip(adaptive_threshold, 0.01, 0.1))

    @property
    def descriptor_size(self) -> int:
        """Total descriptor dimensionality."""
        return self.descriptor_grid_size ** 2 * self.descriptor_num_bins

    def copy(self, **kwargs) -> 'SIFTConfig':
        """
        Create a copy of this config with optional parameter overrides.

        Args:
            **kwargs: Parameters to override in the copy

        Returns:
            New SIFTConfig instance
        """
        import dataclasses
        return dataclasses.replace(self, **kwargs)

    @classmethod
    def for_realtime(cls) -> 'SIFTConfig':
        """Preset for real-time applications (faster, fewer keypoints)."""
        return cls(
            scales_per_octave=2,
            max_keypoints=500,
            contrast_threshold=0.04,
            upscale_first_octave=False
        )

    @classmethod
    def for_small_objects(cls) -> 'SIFTConfig':
        """Preset for detecting small objects (more scales, finer sampling)."""
        return cls(
            scales_per_octave=5,
            sigma_initial=1.2,
            upscale_first_octave=True,
            contrast_threshold=0.02
        )

    @classmethod
    def for_noisy_images(cls) -> 'SIFTConfig':
        """Preset for noisy images (higher thresholds, pre-blur)."""
        return cls(
            contrast_threshold=0.05,
            sigma_initial=1.8,
            denoise_sigma=0.5,
            adaptive_contrast=True
        )

    @classmethod
    def for_high_precision(cls) -> 'SIFTConfig':
        """Preset for high precision matching (more scales, stricter filters)."""
        return cls(
            scales_per_octave=4,
            edge_threshold=5.0,
            contrast_threshold=0.02
        )


@dataclass
class Keypoint:
    """
    Represents a SIFT keypoint.

    Attributes:
        x: X coordinate in the original image
        y: Y coordinate in the original image
        octave: Octave index where keypoint was detected
        scale: Scale (sigma) at which keypoint was detected
        orientation: Dominant orientation in radians [0, 2π)
        response: Strength of the keypoint response (|D(x)|)
    """
    x: float
    y: float
    octave: int
    scale: float
    orientation: float
    response: float

    @property
    def pt(self) -> tuple:
        """Return (x, y) tuple for compatibility."""
        return (self.x, self.y)

    @property
    def size(self) -> float:
        """Return keypoint size (diameter) based on scale."""
        return self.scale * 2


@dataclass
class Match:
    """
    Represents a match between two keypoints.

    Attributes:
        query_idx: Index of keypoint in query descriptors
        train_idx: Index of keypoint in training descriptors
        distance: L2 distance between descriptors
    """
    query_idx: int
    train_idx: int
    distance: float
