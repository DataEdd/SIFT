"""Tests for SIFT Gaussian scale-space module."""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sift.config import SIFTConfig
from sift.gaussian import (
    gaussian_kernel_1d,
    gaussian_blur,
    compute_sigma_diff,
    compute_scale_sigmas,
    build_gaussian_octave,
    build_gaussian_pyramid,
    get_scale_at_octave
)


class TestGaussianKernel:
    """Tests for Gaussian kernel generation."""

    def test_kernel_sums_to_one(self):
        """Test that Gaussian kernel sums to 1."""
        for sigma in [0.5, 1.0, 2.0, 3.0]:
            kernel = gaussian_kernel_1d(sigma)
            assert abs(kernel.sum() - 1.0) < 1e-6

    def test_kernel_symmetry(self):
        """Test that Gaussian kernel is symmetric."""
        kernel = gaussian_kernel_1d(2.0)
        np.testing.assert_array_almost_equal(kernel, kernel[::-1])

    def test_kernel_size(self):
        """Test kernel size is appropriate for sigma."""
        sigma = 2.0
        kernel = gaussian_kernel_1d(sigma)

        # Size should be at least 6*sigma
        assert len(kernel) >= int(6 * sigma)

        # Size should be odd
        assert len(kernel) % 2 == 1


class TestGaussianBlur:
    """Tests for Gaussian blur function."""

    def test_blur_preserves_shape(self):
        """Test that blur preserves image shape."""
        image = np.random.rand(100, 100)
        blurred = gaussian_blur(image, sigma=2.0)
        assert blurred.shape == image.shape

    def test_blur_reduces_variance(self):
        """Test that blur reduces image variance."""
        # Create noisy image
        image = np.random.rand(100, 100)
        blurred = gaussian_blur(image, sigma=3.0)

        # Variance should decrease
        assert np.var(blurred) < np.var(image)

    def test_zero_sigma_unchanged(self):
        """Test that zero sigma returns unchanged image."""
        image = np.random.rand(50, 50)
        blurred = gaussian_blur(image, sigma=0.0)
        np.testing.assert_array_almost_equal(blurred, image)

    def test_blur_smooths_step_edge(self):
        """Test that blur smooths step edges."""
        image = np.zeros((50, 50))
        image[:, 25:] = 1.0

        blurred = gaussian_blur(image, sigma=2.0)

        # Should no longer be a perfect step
        assert blurred[25, 24] > 0
        assert blurred[25, 26] < 1


class TestSigmaDiff:
    """Tests for sigma difference computation."""

    def test_sigma_diff_larger_target(self):
        """Test sigma diff when target > current."""
        diff = compute_sigma_diff(2.0, 1.0)
        expected = np.sqrt(2.0**2 - 1.0**2)
        assert abs(diff - expected) < 1e-6

    def test_sigma_diff_same(self):
        """Test sigma diff when target = current."""
        diff = compute_sigma_diff(1.6, 1.6)
        assert diff == 0.0

    def test_sigma_diff_smaller_target(self):
        """Test sigma diff when target < current."""
        diff = compute_sigma_diff(1.0, 2.0)
        assert diff == 0.0


class TestScaleSigmas:
    """Tests for scale sigma computation."""

    def test_num_scales(self):
        """Test correct number of scales per octave."""
        sigmas = compute_scale_sigmas(1.6, scales_per_octave=3)
        assert len(sigmas) == 6  # s + 3 = 3 + 3 = 6

    def test_first_sigma(self):
        """Test first sigma matches initial."""
        sigma_initial = 1.6
        sigmas = compute_scale_sigmas(sigma_initial, scales_per_octave=3)
        assert sigmas[0] == sigma_initial

    def test_sigmas_increasing(self):
        """Test sigmas are monotonically increasing."""
        sigmas = compute_scale_sigmas(1.6, scales_per_octave=3)
        for i in range(len(sigmas) - 1):
            assert sigmas[i + 1] > sigmas[i]

    def test_octave_doubling(self):
        """Test that sigma doubles over one octave."""
        sigmas = compute_scale_sigmas(1.6, scales_per_octave=3)
        # After scales_per_octave scales, sigma should double
        ratio = sigmas[3] / sigmas[0]
        assert abs(ratio - 2.0) < 0.01


class TestGaussianPyramid:
    """Tests for Gaussian pyramid construction."""

    def test_pyramid_structure(self):
        """Test pyramid has correct structure."""
        image = np.random.rand(256, 256)
        config = SIFTConfig()

        gaussian_pyramid, sigmas = build_gaussian_pyramid(image, config)

        assert len(gaussian_pyramid) == len(sigmas)
        assert len(gaussian_pyramid) > 0

        # Each octave should have same number of scales
        num_scales = len(gaussian_pyramid[0])
        for octave in gaussian_pyramid:
            assert len(octave) == num_scales

    def test_octave_resolution(self):
        """Test octave resolutions decrease by factor of 2."""
        image = np.random.rand(256, 256)
        config = SIFTConfig(upscale_first_octave=False)

        gaussian_pyramid, _ = build_gaussian_pyramid(image, config)

        for i in range(len(gaussian_pyramid) - 1):
            h1, w1 = gaussian_pyramid[i][0].shape
            h2, w2 = gaussian_pyramid[i + 1][0].shape

            assert h2 == h1 // 2
            assert w2 == w1 // 2

    def test_upscale_first_octave(self):
        """Test upscale_first_octave doubles initial resolution."""
        image = np.random.rand(128, 128)

        config_upscale = SIFTConfig(upscale_first_octave=True)
        config_no_upscale = SIFTConfig(upscale_first_octave=False)

        pyramid_up, _ = build_gaussian_pyramid(image, config_upscale)
        pyramid_no, _ = build_gaussian_pyramid(image, config_no_upscale)

        h_up, w_up = pyramid_up[0][0].shape
        h_no, w_no = pyramid_no[0][0].shape

        assert h_up == 2 * h_no
        assert w_up == 2 * w_no

    def test_blur_increases_per_scale(self):
        """Test blur level increases per scale in octave."""
        image = np.random.rand(256, 256)
        config = SIFTConfig()

        gaussian_pyramid, _ = build_gaussian_pyramid(image, config)

        # Check that variance decreases (more blur) at higher scales
        octave = gaussian_pyramid[0]
        variances = [np.var(img) for img in octave]

        for i in range(len(variances) - 1):
            assert variances[i + 1] <= variances[i] * 1.1  # Allow some tolerance


class TestGetScaleAtOctave:
    """Tests for scale computation at octave."""

    def test_scale_at_first_octave(self):
        """Test scale at first octave (no upscaling)."""
        sigmas = np.array([1.6, 2.0, 2.5, 3.2])

        scale = get_scale_at_octave(0, 0, sigmas, upscale_first_octave=False)
        assert scale == 1.6

    def test_scale_at_second_octave(self):
        """Test scale doubles at each octave."""
        sigmas = np.array([1.6, 2.0, 2.5, 3.2])

        scale_oct0 = get_scale_at_octave(0, 0, sigmas, upscale_first_octave=False)
        scale_oct1 = get_scale_at_octave(1, 0, sigmas, upscale_first_octave=False)

        assert abs(scale_oct1 - 2 * scale_oct0) < 0.01

    def test_scale_with_upscaling(self):
        """Test scale computation with upscale_first_octave."""
        sigmas = np.array([1.6, 2.0, 2.5, 3.2])

        # With upscaling, octave 0 is at 0.5x scale factor
        scale = get_scale_at_octave(0, 0, sigmas, upscale_first_octave=True)
        assert scale == 0.8  # 1.6 * 2^(0-1) = 1.6 * 0.5
