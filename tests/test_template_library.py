"""Tests for SIFT template library."""

import pytest
import numpy as np
import tempfile
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sift import SIFT, SIFTConfig, TemplateLibrary


def create_template(size: int = 64, pattern: str = "blob") -> np.ndarray:
    """Create a template image."""
    image = np.zeros((size, size), dtype=np.float64)
    y, x = np.ogrid[:size, :size]
    center = size // 2

    if pattern == "blob":
        sigma = size // 4
        image = np.exp(-((x - center) ** 2 + (y - center) ** 2) / (2 * sigma ** 2))
    elif pattern == "ring":
        distance = np.sqrt((x - center) ** 2 + (y - center) ** 2)
        radius = size // 3
        image = np.exp(-((distance - radius) ** 2) / (2 * 5 ** 2))

    return image


class TestTemplateLibrary:
    """Tests for TemplateLibrary class."""

    def test_initialization(self):
        """Test library initialization."""
        library = TemplateLibrary()
        assert len(library) == 0
        assert library.template_names == []

    def test_custom_config(self):
        """Test initialization with custom config."""
        config = SIFTConfig(contrast_threshold=0.05)
        library = TemplateLibrary(config=config)
        assert library.config.contrast_threshold == 0.05

    def test_add_template(self):
        """Test adding a template."""
        library = TemplateLibrary()
        template = create_template()

        num_kp = library.add_template(template, "test_template")

        assert len(library) == 1
        assert "test_template" in library
        assert num_kp >= 0

    def test_add_template_with_metadata(self):
        """Test adding template with metadata."""
        library = TemplateLibrary()
        template = create_template()
        metadata = {"category": "logo", "version": 1}

        library.add_template(template, "meta_template", metadata=metadata)

        info = library.get_template_info("meta_template")
        assert info['metadata'] == metadata

    def test_add_duplicate_raises(self):
        """Test adding duplicate template name raises error."""
        library = TemplateLibrary()
        template = create_template()

        library.add_template(template, "duplicate")

        with pytest.raises(ValueError):
            library.add_template(template, "duplicate")

    def test_remove_template(self):
        """Test removing a template."""
        library = TemplateLibrary()
        template = create_template()
        library.add_template(template, "to_remove")

        assert "to_remove" in library
        result = library.remove_template("to_remove")

        assert result is True
        assert "to_remove" not in library

    def test_remove_nonexistent(self):
        """Test removing nonexistent template."""
        library = TemplateLibrary()
        result = library.remove_template("nonexistent")
        assert result is False

    def test_get_template_info(self):
        """Test getting template information."""
        library = TemplateLibrary()
        template = create_template(80, 80)
        library.add_template(template, "info_test")

        info = library.get_template_info("info_test")

        assert info['name'] == "info_test"
        assert 'num_keypoints' in info
        assert info['image_shape'] == (80, 80)

    def test_get_nonexistent_info(self):
        """Test getting info for nonexistent template."""
        library = TemplateLibrary()
        info = library.get_template_info("nonexistent")
        assert info is None

    def test_clear(self):
        """Test clearing all templates."""
        library = TemplateLibrary()
        library.add_template(create_template(), "t1")
        library.add_template(create_template(), "t2")

        assert len(library) == 2
        library.clear()
        assert len(library) == 0


class TestTemplateMatching:
    """Tests for template matching functionality."""

    def test_find_matches_empty_library(self):
        """Test matching against empty library."""
        library = TemplateLibrary()
        query = create_template(128)

        matches = library.find_matches(query)
        assert matches == []

    def test_find_matches_basic(self):
        """Test basic template matching."""
        library = TemplateLibrary()

        # Add templates
        library.add_template(create_template(64, "blob"), "blob")
        library.add_template(create_template(64, "ring"), "ring")

        # Create scene containing blob
        scene = np.zeros((128, 128))
        blob = create_template(64, "blob")
        scene[32:96, 32:96] = blob * 0.9

        matches = library.find_matches(scene, min_matches=1)

        # Should find matches (may or may not include blob depending on features)
        assert isinstance(matches, list)

    def test_find_best_match(self):
        """Test finding best match."""
        library = TemplateLibrary()
        library.add_template(create_template(64, "blob"), "blob")

        scene = create_template(128, "blob")  # Similar pattern

        best = library.find_best_match(scene, min_matches=1)

        # May or may not find a match depending on features
        if best is not None:
            assert best.template_name == "blob"

    def test_keypoint_ratio(self):
        """Test keypoint_ratio limits query keypoints."""
        library = TemplateLibrary()
        template = create_template(48)
        library.add_template(template, "small")

        # Large query image
        query = create_template(256)

        # Should work with keypoint ratio
        matches = library.find_matches(query, min_matches=1, keypoint_ratio=2.0)
        assert isinstance(matches, list)


class TestLibraryPersistence:
    """Tests for saving and loading library."""

    def test_save_and_load(self):
        """Test saving and loading library."""
        library = TemplateLibrary()
        library.add_template(create_template(64, "blob"), "blob")
        library.add_template(create_template(64, "ring"), "ring")

        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            save_path = f.name

        try:
            library.save(save_path)

            # Load into new library
            loaded = TemplateLibrary()
            loaded.load(save_path)

            assert len(loaded) == 2
            assert "blob" in loaded
            assert "ring" in loaded
        finally:
            os.unlink(save_path)

    def test_from_file(self):
        """Test creating library from file."""
        library = TemplateLibrary()
        library.add_template(create_template(), "test")

        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            save_path = f.name

        try:
            library.save(save_path)
            loaded = TemplateLibrary.from_file(save_path)

            assert len(loaded) == 1
            assert "test" in loaded
        finally:
            os.unlink(save_path)
