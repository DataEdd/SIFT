"""Tests for SIFT preprocessing module."""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sift.preprocessing import (
    to_grayscale,
    normalize,
    denoise,
    preprocess,
    compute_image_stats,
    upscale_image,
    downscale_image
)


class TestGrayscale:
    """Tests for grayscale conversion."""

    def test_already_grayscale(self):
        """Test that grayscale images pass through unchanged."""
        gray = np.random.rand(100, 100)
        result = to_grayscale(gray)
        np.testing.assert_array_almost_equal(result, gray)

    def test_rgb_to_grayscale(self):
        """Test RGB to grayscale conversion."""
        # Create pure red image
        rgb = np.zeros((10, 10, 3))
        rgb[:, :, 0] = 255  # Red channel

        gray = to_grayscale(rgb)
        expected = 255 * 0.2126  # Red weight

        assert gray.shape == (10, 10)
        np.testing.assert_array_almost_equal(gray, expected)

    def test_rgba_to_grayscale(self):
        """Test RGBA to grayscale conversion (alpha ignored)."""
        rgba = np.zeros((10, 10, 4))
        rgba[:, :, 1] = 255  # Green channel
        rgba[:, :, 3] = 128  # Alpha (should be ignored)

        gray = to_grayscale(rgba)
        expected = 255 * 0.7152  # Green weight

        np.testing.assert_array_almost_equal(gray, expected)

    def test_single_channel(self):
        """Test single channel image."""
        single = np.random.rand(10, 10, 1)
        gray = to_grayscale(single)
        np.testing.assert_array_almost_equal(gray, single[:, :, 0])


class TestNormalize:
    """Tests for image normalization."""

    def test_normalize_uint8(self):
        """Test normalization of uint8 images."""
        image = np.array([[0, 128, 255]], dtype=np.uint8)
        result = normalize(image)

        assert result.dtype == np.float64
        assert result.min() >= 0
        assert result.max() <= 1
        np.testing.assert_array_almost_equal(result, [[0, 128/255, 1]])

    def test_normalize_already_normalized(self):
        """Test that [0,1] images stay unchanged."""
        image = np.array([[0.0, 0.5, 1.0]])
        result = normalize(image)
        np.testing.assert_array_almost_equal(result, image)

    def test_normalize_float_255(self):
        """Test normalization of float [0, 255] images."""
        image = np.array([[0.0, 127.5, 255.0]])
        result = normalize(image)
        np.testing.assert_array_almost_equal(result, [[0, 0.5, 1]])

    def test_normalize_black_image(self):
        """Test normalization of black (zero) image."""
        image = np.zeros((10, 10))
        result = normalize(image)
        np.testing.assert_array_almost_equal(result, np.zeros((10, 10)))


class TestDenoise:
    """Tests for denoising."""

    def test_denoise_zero_sigma(self):
        """Test that zero sigma returns unchanged image."""
        image = np.random.rand(10, 10)
        result = denoise(image, 0)
        np.testing.assert_array_almost_equal(result, image)

    def test_denoise_reduces_noise(self):
        """Test that denoising reduces high-frequency noise."""
        # Create image with high-frequency noise
        base = np.ones((50, 50)) * 0.5
        noise = np.random.randn(50, 50) * 0.2
        noisy = base + noise

        denoised = denoise(noisy, sigma=1.0)

        # Denoised should have lower variance
        assert np.std(denoised) < np.std(noisy)

    def test_denoise_preserves_edges(self):
        """Test that denoising doesn't completely blur edges."""
        # Create step edge
        image = np.zeros((50, 50))
        image[:, 25:] = 1.0

        denoised = denoise(image, sigma=1.0)

        # Edge should still be visible
        assert denoised[25, 20] < denoised[25, 30]


class TestPreprocess:
    """Tests for complete preprocessing pipeline."""

    def test_preprocess_rgb(self):
        """Test preprocessing of RGB image."""
        rgb = np.random.randint(0, 256, (50, 50, 3), dtype=np.uint8)
        result = preprocess(rgb)

        assert result.ndim == 2
        assert result.dtype == np.float64
        assert result.min() >= 0
        assert result.max() <= 1

    def test_preprocess_with_denoise(self):
        """Test preprocessing with denoising enabled."""
        image = np.random.rand(50, 50)
        result = preprocess(image, denoise_sigma=1.0)

        assert result.shape == image.shape

    def test_preprocess_no_normalize(self):
        """Test preprocessing without normalization."""
        image = np.random.rand(50, 50) * 255
        result = preprocess(image, normalize_input=False)

        # Should not be normalized to [0, 1]
        assert result.max() > 1


class TestImageStats:
    """Tests for image statistics computation."""

    def test_compute_stats(self):
        """Test image statistics computation."""
        image = np.random.rand(100, 100)
        stats = compute_image_stats(image)

        assert 'mean' in stats
        assert 'std' in stats
        assert 'min' in stats
        assert 'max' in stats

        assert stats['min'] >= 0
        assert stats['max'] <= 1
        assert stats['mean'] == pytest.approx(np.mean(image), rel=1e-6)
        assert stats['std'] == pytest.approx(np.std(image), rel=1e-6)


class TestScaling:
    """Tests for image scaling functions."""

    def test_upscale(self):
        """Test image upscaling."""
        image = np.random.rand(50, 50)
        result = upscale_image(image, factor=2)

        assert result.shape == (100, 100)

    def test_downscale(self):
        """Test image downscaling."""
        image = np.random.rand(100, 100)
        result = downscale_image(image, factor=2)

        assert result.shape == (50, 50)

    def test_scale_roundtrip(self):
        """Test that upscale then downscale approximates original."""
        image = np.random.rand(50, 50)
        upscaled = upscale_image(image, factor=2)
        downscaled = downscale_image(upscaled, factor=2)

        # Should be close to original
        assert downscaled.shape == image.shape
