"""
SIFT - Scale-Invariant Feature Transform

A pure Python implementation of the SIFT algorithm for feature detection and matching.
No OpenCV dependency - built from scratch using numpy and scipy.

Basic Usage:
    from sift import SIFT, SIFTConfig

    # Default configuration
    sift = SIFT()
    keypoints, descriptors = sift.detect_and_compute(image)

    # Custom configuration
    config = SIFTConfig(contrast_threshold=0.05, max_keypoints=500)
    sift = SIFT(config)
    keypoints, descriptors = sift.detect_and_compute(image)

Template Matching:
    from sift import TemplateLibrary

    library = TemplateLibrary()
    library.add_template(logo_image, name="company_logo")
    matches = library.find_matches(query_image)

Configuration Presets:
    config = SIFTConfig.for_realtime()      # Fast, fewer keypoints
    config = SIFTConfig.for_small_objects() # Detect small features
    config = SIFTConfig.for_noisy_images()  # Handle noisy inputs
    config = SIFTConfig.for_high_precision() # Maximum accuracy
"""

from .config import SIFTConfig, Keypoint, Match
from .sift import SIFT
from .template_library import TemplateLibrary, TemplateMatch
from .matching import match_descriptors, ratio_test

__version__ = "1.0.0"
__author__ = "SIFT Implementation"

__all__ = [
    # Main classes
    "SIFT",
    "SIFTConfig",
    "TemplateLibrary",
    # Data classes
    "Keypoint",
    "Match",
    "TemplateMatch",
    # Functions
    "match_descriptors",
    "ratio_test",
]
