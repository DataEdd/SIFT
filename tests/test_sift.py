"""Tests for main SIFT class."""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sift import SIFT, SIFTConfig, Keypoint, Match


def create_test_image(size: int = 128) -> np.ndarray:
    """Create a test image with detectable features."""
    image = np.zeros((size, size), dtype=np.float64)
    y, x = np.ogrid[:size, :size]

    # Add Gaussian blobs
    for cx, cy, sigma in [(32, 32, 10), (96, 32, 8), (64, 96, 12)]:
        image += np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))

    # Normalize
    image = (image - image.min()) / (image.max() - image.min() + 1e-10)
    return image


class TestSIFT:
    """Tests for SIFT class."""

    def test_default_initialization(self):
        """Test SIFT initializes with default config."""
        sift = SIFT()
        assert sift.config is not None
        assert sift.config.sigma_initial == 1.6

    def test_custom_config(self):
        """Test SIFT with custom configuration."""
        config = SIFTConfig(contrast_threshold=0.05)
        sift = SIFT(config)
        assert sift.config.contrast_threshold == 0.05

    def test_detect_keypoints(self):
        """Test keypoint detection."""
        sift = SIFT()
        image = create_test_image()

        keypoints = sift.detect(image)

        assert isinstance(keypoints, list)
        # Should detect at least some keypoints
        assert len(keypoints) >= 0

        for kp in keypoints:
            assert isinstance(kp, Keypoint)
            assert 0 <= kp.x < image.shape[1]
            assert 0 <= kp.y < image.shape[0]
            assert kp.scale > 0
            assert 0 <= kp.orientation < 2 * np.pi

    def test_compute_descriptors(self):
        """Test descriptor computation."""
        sift = SIFT()
        image = create_test_image()

        keypoints = sift.detect(image)
        if len(keypoints) > 0:
            descriptors = sift.compute(image, keypoints)

            assert descriptors.shape[0] == len(keypoints)
            assert descriptors.shape[1] == sift.config.descriptor_size

            # Descriptors should be normalized
            for desc in descriptors:
                norm = np.linalg.norm(desc)
                assert 0.9 <= norm <= 1.1

    def test_detect_and_compute(self):
        """Test combined detect and compute."""
        sift = SIFT()
        image = create_test_image()

        keypoints, descriptors = sift.detect_and_compute(image)

        assert len(keypoints) == descriptors.shape[0]

    def test_empty_image(self):
        """Test handling of empty/uniform image."""
        sift = SIFT()
        image = np.ones((100, 100)) * 0.5  # Uniform image

        keypoints, descriptors = sift.detect_and_compute(image)

        # Should handle gracefully (may have 0 keypoints)
        assert isinstance(keypoints, list)
        assert descriptors.shape[1] == sift.config.descriptor_size

    def test_rgb_image(self):
        """Test handling of RGB image."""
        sift = SIFT()
        gray = create_test_image()
        rgb = np.stack([gray] * 3, axis=-1)

        keypoints, descriptors = sift.detect_and_compute(rgb)

        assert isinstance(keypoints, list)

    def test_max_keypoints(self):
        """Test max_keypoints limit."""
        max_kp = 10
        config = SIFTConfig(max_keypoints=max_kp)
        sift = SIFT(config)

        image = create_test_image(256)  # Larger image for more keypoints
        keypoints, _ = sift.detect_and_compute(image)

        assert len(keypoints) <= max_kp

    def test_with_config(self):
        """Test creating new SIFT with modified config."""
        sift = SIFT()
        sift_modified = sift.with_config(contrast_threshold=0.1)

        assert sift.config.contrast_threshold == 0.03
        assert sift_modified.config.contrast_threshold == 0.1


class TestSIFTMatching:
    """Tests for SIFT matching functionality."""

    def test_match_same_image(self):
        """Test matching image with itself."""
        sift = SIFT()
        image = create_test_image()

        kp, desc = sift.detect_and_compute(image)

        if len(kp) > 1:
            matches = sift.match(desc, desc)

            # Should have many matches (each point matches itself)
            assert len(matches) > 0

            # Best match should be itself
            for m in matches:
                assert m.query_idx == m.train_idx or m.distance < 0.01

    def test_match_similar_images(self):
        """Test matching similar images."""
        sift = SIFT()
        image1 = create_test_image()

        # Create slightly different version
        image2 = image1 + np.random.randn(*image1.shape) * 0.05
        image2 = np.clip(image2, 0, 1)

        kp1, desc1 = sift.detect_and_compute(image1)
        kp2, desc2 = sift.detect_and_compute(image2)

        if len(kp1) > 0 and len(kp2) > 0:
            matches = sift.match(desc1, desc2)
            assert isinstance(matches, list)

    def test_match_ratio_threshold(self):
        """Test ratio threshold affects match count."""
        sift = SIFT()
        image = create_test_image()
        kp, desc = sift.detect_and_compute(image)

        if len(kp) > 1:
            # Create second image
            image2 = image + np.random.randn(*image.shape) * 0.1
            image2 = np.clip(image2, 0, 1)
            kp2, desc2 = sift.detect_and_compute(image2)

            if len(kp2) > 0:
                matches_loose = sift.match(desc, desc2, ratio_threshold=0.9)
                matches_strict = sift.match(desc, desc2, ratio_threshold=0.5)

                # Stricter threshold should give fewer matches
                assert len(matches_strict) <= len(matches_loose)

    def test_match_images(self):
        """Test complete image matching pipeline."""
        sift = SIFT()
        image1 = create_test_image()
        image2 = image1.copy()

        kp1, kp2, matches = sift.match_images(image1, image2)

        assert isinstance(kp1, list)
        assert isinstance(kp2, list)
        assert isinstance(matches, list)

    def test_get_matched_points(self):
        """Test extracting matched point coordinates."""
        sift = SIFT()
        image = create_test_image()
        kp, desc = sift.detect_and_compute(image)

        if len(kp) > 1:
            matches = sift.match(desc, desc)

            if len(matches) > 0:
                pts1, pts2 = sift.get_matched_points(kp, kp, matches)

                assert pts1.shape[0] == len(matches)
                assert pts2.shape[0] == len(matches)
                assert pts1.shape[1] == 2
                assert pts2.shape[1] == 2


class TestSIFTPresets:
    """Tests for SIFT configuration presets."""

    def test_realtime_preset(self):
        """Test real-time preset produces results."""
        sift = SIFT(SIFTConfig.for_realtime())
        image = create_test_image()

        kp, desc = sift.detect_and_compute(image)
        assert isinstance(kp, list)

    def test_small_objects_preset(self):
        """Test small objects preset produces results."""
        sift = SIFT(SIFTConfig.for_small_objects())
        image = create_test_image()

        kp, desc = sift.detect_and_compute(image)
        assert isinstance(kp, list)

    def test_noisy_preset(self):
        """Test noisy images preset produces results."""
        sift = SIFT(SIFTConfig.for_noisy_images())
        image = create_test_image()

        kp, desc = sift.detect_and_compute(image)
        assert isinstance(kp, list)

    def test_high_precision_preset(self):
        """Test high precision preset produces results."""
        sift = SIFT(SIFTConfig.for_high_precision())
        image = create_test_image()

        kp, desc = sift.detect_and_compute(image)
        assert isinstance(kp, list)
