"""
SIFT Main Module

Provides the main SIFT class that integrates all components:
- Preprocessing
- Scale-space construction
- Keypoint detection
- Orientation assignment
- Descriptor generation
- Feature matching

This is the primary interface for using SIFT in your projects.
"""

import numpy as np
from typing import List, Tuple, Optional, Union
from .config import SIFTConfig, Keypoint, Match
from .preprocessing import preprocess, compute_image_stats
from .gaussian import build_gaussian_pyramid
from .dog import build_dog_pyramid
from .keypoints import detect_keypoints
from .orientation import assign_orientations
from .descriptors import compute_descriptors
from .matching import match_descriptors


class SIFT:
    """
    Scale-Invariant Feature Transform (SIFT) detector and descriptor.

    This class provides a complete SIFT implementation for:
    - Detecting keypoints in images
    - Computing descriptors for keypoints
    - Matching features between images

    All algorithm parameters can be customized via SIFTConfig.

    Basic Usage:
        sift = SIFT()
        keypoints, descriptors = sift.detect_and_compute(image)

    Custom Configuration:
        config = SIFTConfig(contrast_threshold=0.05, max_keypoints=500)
        sift = SIFT(config)

    Presets:
        sift = SIFT(SIFTConfig.for_realtime())
        sift = SIFT(SIFTConfig.for_noisy_images())
    """

    def __init__(self, config: Optional[SIFTConfig] = None):
        """
        Initialize SIFT with optional custom configuration.

        Args:
            config: SIFT configuration. If None, uses default parameters.
        """
        self._config = config if config is not None else SIFTConfig()

        # Cache for reusing pyramids when processing the same image
        self._cache = {}

    @property
    def config(self) -> SIFTConfig:
        """Get the current configuration."""
        return self._config

    def with_config(self, **kwargs) -> 'SIFT':
        """
        Create a new SIFT instance with modified configuration.

        Args:
            **kwargs: Configuration parameters to override

        Returns:
            New SIFT instance with updated configuration

        Example:
            sift = SIFT()
            sift_strict = sift.with_config(contrast_threshold=0.05)
        """
        new_config = self._config.copy(**kwargs)
        return SIFT(new_config)

    def _preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Preprocess an image for SIFT.

        Args:
            image: Input image (grayscale or color)

        Returns:
            Tuple of (preprocessed_image, image_stats)
        """
        preprocessed = preprocess(
            image,
            normalize_input=self._config.normalize_input,
            denoise_sigma=self._config.denoise_sigma
        )
        stats = compute_image_stats(preprocessed)
        return preprocessed, stats

    def _build_pyramids(
        self,
        image: np.ndarray
    ) -> Tuple[List[List[np.ndarray]], List[List[np.ndarray]], List[np.ndarray]]:
        """
        Build Gaussian and DoG pyramids.

        Args:
            image: Preprocessed grayscale image

        Returns:
            Tuple of (gaussian_pyramid, dog_pyramid, sigmas_per_octave)
        """
        gaussian_pyramid, sigmas_per_octave = build_gaussian_pyramid(
            image, self._config
        )
        dog_pyramid = build_dog_pyramid(gaussian_pyramid)
        return gaussian_pyramid, dog_pyramid, sigmas_per_octave

    def detect(self, image: np.ndarray) -> List[Keypoint]:
        """
        Detect keypoints in an image.

        This performs the full SIFT keypoint detection:
        1. Preprocessing
        2. Scale-space construction
        3. DoG pyramid computation
        4. Extrema detection and filtering
        5. Orientation assignment

        Args:
            image: Input image (grayscale or color, any dtype)

        Returns:
            List of detected keypoints with orientations
        """
        # Preprocess
        preprocessed, stats = self._preprocess(image)

        # Build pyramids
        gaussian_pyramid, dog_pyramid, sigmas_per_octave = self._build_pyramids(
            preprocessed
        )

        # Detect keypoints
        keypoints = detect_keypoints(
            dog_pyramid,
            gaussian_pyramid,
            sigmas_per_octave,
            self._config,
            image_std=stats['std']
        )

        # Assign orientations
        keypoints = assign_orientations(
            keypoints,
            gaussian_pyramid,
            self._config
        )

        # Store in cache for compute()
        self._cache['gaussian_pyramid'] = gaussian_pyramid
        self._cache['preprocessed'] = preprocessed

        return keypoints

    def compute(
        self,
        image: np.ndarray,
        keypoints: List[Keypoint]
    ) -> np.ndarray:
        """
        Compute descriptors for given keypoints.

        If detect() was called on the same image, uses cached pyramids
        for efficiency. Otherwise, builds new pyramids.

        Args:
            image: Input image (should be same as used for detection)
            keypoints: List of keypoints to compute descriptors for

        Returns:
            Array of descriptors, shape (num_keypoints, descriptor_size)
        """
        if len(keypoints) == 0:
            return np.zeros((0, self._config.descriptor_size))

        # Check if we have cached pyramids
        if 'gaussian_pyramid' in self._cache:
            gaussian_pyramid = self._cache['gaussian_pyramid']
        else:
            preprocessed, _ = self._preprocess(image)
            gaussian_pyramid, _, _ = self._build_pyramids(preprocessed)

        # Compute descriptors
        descriptors = compute_descriptors(
            keypoints,
            gaussian_pyramid,
            self._config
        )

        return descriptors

    def detect_and_compute(
        self,
        image: np.ndarray
    ) -> Tuple[List[Keypoint], np.ndarray]:
        """
        Detect keypoints and compute descriptors in one call.

        This is more efficient than calling detect() and compute()
        separately as it reuses intermediate computations.

        Args:
            image: Input image (grayscale or color, any dtype)

        Returns:
            Tuple of (keypoints, descriptors)
            - keypoints: List of detected Keypoint objects
            - descriptors: Array of shape (num_keypoints, 128)
        """
        # Preprocess
        preprocessed, stats = self._preprocess(image)

        # Build pyramids
        gaussian_pyramid, dog_pyramid, sigmas_per_octave = self._build_pyramids(
            preprocessed
        )

        # Detect keypoints
        keypoints = detect_keypoints(
            dog_pyramid,
            gaussian_pyramid,
            sigmas_per_octave,
            self._config,
            image_std=stats['std']
        )

        # Assign orientations
        keypoints = assign_orientations(
            keypoints,
            gaussian_pyramid,
            self._config
        )

        # Compute descriptors
        descriptors = compute_descriptors(
            keypoints,
            gaussian_pyramid,
            self._config
        )

        # Clear cache
        self._cache = {}

        return keypoints, descriptors

    def match(
        self,
        descriptors1: np.ndarray,
        descriptors2: np.ndarray,
        ratio_threshold: float = 0.75,
        cross_check: bool = False
    ) -> List[Match]:
        """
        Match descriptors between two sets.

        Uses Lowe's ratio test to filter ambiguous matches.
        Optionally applies cross-checking for more reliable matches.

        Args:
            descriptors1: First set of descriptors (query)
            descriptors2: Second set of descriptors (train)
            ratio_threshold: Ratio test threshold (default 0.75)
                           Lower = stricter, fewer matches
                           Higher = more matches, more false positives
            cross_check: If True, only keep mutual best matches

        Returns:
            List of Match objects with query_idx, train_idx, and distance
        """
        return match_descriptors(
            descriptors1,
            descriptors2,
            ratio_threshold=ratio_threshold,
            cross_check=cross_check
        )

    def match_images(
        self,
        image1: np.ndarray,
        image2: np.ndarray,
        ratio_threshold: float = 0.75,
        cross_check: bool = False
    ) -> Tuple[List[Keypoint], List[Keypoint], List[Match]]:
        """
        Detect, compute, and match features between two images.

        Convenience method that performs the complete matching pipeline.

        Args:
            image1: First image
            image2: Second image
            ratio_threshold: Ratio test threshold
            cross_check: Whether to apply cross-check filtering

        Returns:
            Tuple of (keypoints1, keypoints2, matches)
        """
        keypoints1, descriptors1 = self.detect_and_compute(image1)
        keypoints2, descriptors2 = self.detect_and_compute(image2)

        matches = self.match(
            descriptors1,
            descriptors2,
            ratio_threshold=ratio_threshold,
            cross_check=cross_check
        )

        return keypoints1, keypoints2, matches

    def get_matched_points(
        self,
        keypoints1: List[Keypoint],
        keypoints2: List[Keypoint],
        matches: List[Match]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get matched point coordinates from keypoints and matches.

        Useful for computing homography or other geometric transformations.

        Args:
            keypoints1: Keypoints from first image
            keypoints2: Keypoints from second image
            matches: Matches between the keypoint sets

        Returns:
            Tuple of (points1, points2) where each is shape (N, 2)
        """
        points1 = np.array([[keypoints1[m.query_idx].x, keypoints1[m.query_idx].y]
                           for m in matches])
        points2 = np.array([[keypoints2[m.train_idx].x, keypoints2[m.train_idx].y]
                           for m in matches])
        return points1, points2

    def __repr__(self) -> str:
        return f"SIFT(config={self._config})"
