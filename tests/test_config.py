"""Tests for SIFT configuration module."""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sift.config import SIFTConfig, Keypoint, Match


class TestSIFTConfig:
    """Tests for SIFTConfig class."""

    def test_default_config(self):
        """Test default configuration values."""
        config = SIFTConfig()

        assert config.sigma_initial == 1.6
        assert config.sigma_min == 0.5
        assert config.num_octaves is None
        assert config.scales_per_octave == 3
        assert config.contrast_threshold == 0.03
        assert config.edge_threshold == 10.0
        assert config.adaptive_contrast is False
        assert config.max_keypoints is None
        assert config.descriptor_size == 128  # 4*4*8

    def test_custom_config(self):
        """Test custom configuration."""
        config = SIFTConfig(
            sigma_initial=2.0,
            contrast_threshold=0.05,
            max_keypoints=500
        )

        assert config.sigma_initial == 2.0
        assert config.contrast_threshold == 0.05
        assert config.max_keypoints == 500

    def test_config_validation(self):
        """Test configuration validation."""
        # Invalid sigma_initial
        with pytest.raises(ValueError):
            SIFTConfig(sigma_initial=-1.0)

        # Invalid contrast_threshold
        with pytest.raises(ValueError):
            SIFTConfig(contrast_threshold=-0.01)

        # Invalid edge_threshold
        with pytest.raises(ValueError):
            SIFTConfig(edge_threshold=0)

        # Invalid max_keypoints
        with pytest.raises(ValueError):
            SIFTConfig(max_keypoints=0)

    def test_compute_num_octaves(self):
        """Test automatic octave computation."""
        config = SIFTConfig()

        # 512x512 image
        num_octaves = config.compute_num_octaves(512, 512)
        assert num_octaves >= 1

        # Small image
        num_octaves_small = config.compute_num_octaves(64, 64)
        assert num_octaves_small < num_octaves

        # With upscaling
        config_upscale = SIFTConfig(upscale_first_octave=True)
        num_octaves_upscale = config_upscale.compute_num_octaves(256, 256)

        config_no_upscale = SIFTConfig(upscale_first_octave=False)
        num_octaves_no_upscale = config_no_upscale.compute_num_octaves(256, 256)

        # Upscaling should allow more octaves
        assert num_octaves_upscale >= num_octaves_no_upscale

    def test_adaptive_contrast_threshold(self):
        """Test adaptive contrast threshold computation."""
        config = SIFTConfig(
            contrast_threshold=0.03,
            adaptive_contrast=True
        )

        # Normal image (std ≈ 0.18)
        threshold_normal = config.compute_adaptive_contrast_threshold(0.18)
        assert abs(threshold_normal - 0.03) < 0.001

        # Low contrast image
        threshold_low = config.compute_adaptive_contrast_threshold(0.09)
        assert threshold_low < 0.03

        # High contrast image
        threshold_high = config.compute_adaptive_contrast_threshold(0.36)
        assert threshold_high > 0.03

        # Thresholds should be clamped
        threshold_very_low = config.compute_adaptive_contrast_threshold(0.01)
        assert threshold_very_low >= 0.01

        threshold_very_high = config.compute_adaptive_contrast_threshold(1.0)
        assert threshold_very_high <= 0.1

    def test_config_copy(self):
        """Test configuration copying."""
        original = SIFTConfig(sigma_initial=1.6, contrast_threshold=0.03)
        copy = original.copy(sigma_initial=2.0)

        assert original.sigma_initial == 1.6
        assert copy.sigma_initial == 2.0
        assert original.contrast_threshold == copy.contrast_threshold

    def test_presets(self):
        """Test configuration presets."""
        realtime = SIFTConfig.for_realtime()
        assert realtime.max_keypoints is not None
        assert realtime.scales_per_octave == 2

        small_objects = SIFTConfig.for_small_objects()
        assert small_objects.scales_per_octave > 3
        assert small_objects.upscale_first_octave is True

        noisy = SIFTConfig.for_noisy_images()
        assert noisy.contrast_threshold > 0.03
        assert noisy.denoise_sigma is not None

        high_precision = SIFTConfig.for_high_precision()
        assert high_precision.edge_threshold < 10

    def test_descriptor_size(self):
        """Test descriptor size calculation."""
        config = SIFTConfig(
            descriptor_grid_size=4,
            descriptor_num_bins=8
        )
        assert config.descriptor_size == 128

        config2 = SIFTConfig(
            descriptor_grid_size=2,
            descriptor_num_bins=8
        )
        assert config2.descriptor_size == 32


class TestKeypoint:
    """Tests for Keypoint class."""

    def test_keypoint_creation(self):
        """Test keypoint creation."""
        kp = Keypoint(
            x=100.5,
            y=200.3,
            octave=1,
            scale=3.2,
            orientation=1.57,
            response=0.05
        )

        assert kp.x == 100.5
        assert kp.y == 200.3
        assert kp.octave == 1
        assert kp.scale == 3.2
        assert abs(kp.orientation - 1.57) < 0.001
        assert kp.response == 0.05

    def test_keypoint_pt(self):
        """Test keypoint pt property."""
        kp = Keypoint(x=100, y=200, octave=0, scale=1.6, orientation=0, response=0.1)
        assert kp.pt == (100, 200)

    def test_keypoint_size(self):
        """Test keypoint size property."""
        kp = Keypoint(x=0, y=0, octave=0, scale=3.0, orientation=0, response=0.1)
        assert kp.size == 6.0  # 2 * scale


class TestMatch:
    """Tests for Match class."""

    def test_match_creation(self):
        """Test match creation."""
        match = Match(query_idx=5, train_idx=10, distance=0.5)

        assert match.query_idx == 5
        assert match.train_idx == 10
        assert match.distance == 0.5
