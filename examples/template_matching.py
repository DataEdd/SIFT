#!/usr/bin/env python3
"""
SIFT Template Matching Example

Demonstrates how to use the TemplateLibrary for:
1. Adding template images
2. Matching against multiple templates
3. Using keypoint_ratio for efficiency
4. Saving and loading the library
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sift import SIFT, SIFTConfig, TemplateLibrary


def create_template_image(pattern_type: str, size: int = 64) -> np.ndarray:
    """Create different template patterns."""
    image = np.zeros((size, size), dtype=np.float64)
    y, x = np.ogrid[:size, :size]
    center = size // 2

    if pattern_type == "blob":
        # Gaussian blob
        sigma = size // 4
        image = np.exp(-((x - center) ** 2 + (y - center) ** 2) / (2 * sigma ** 2))

    elif pattern_type == "ring":
        # Ring pattern
        distance = np.sqrt((x - center) ** 2 + (y - center) ** 2)
        radius = size // 3
        thickness = size // 8
        image = np.exp(-((distance - radius) ** 2) / (2 * thickness ** 2))

    elif pattern_type == "cross":
        # Cross pattern
        image[center - 3:center + 3, :] = 0.8
        image[:, center - 3:center + 3] = 0.8
        image = np.clip(image, 0, 1)

    elif pattern_type == "corner":
        # L-shaped corner
        image[:size // 2, :size // 4] = 0.8
        image[:size // 4, :size // 2] = 0.8

    return image


def create_scene_with_templates(size: int = 256) -> tuple:
    """Create a scene image containing multiple template patterns."""
    scene = np.random.rand(size, size) * 0.2  # Background noise

    # Add templates at different positions and scales
    templates_in_scene = []

    # Add blob at position (50, 50)
    blob = create_template_image("blob", 64)
    scene[30:94, 30:94] = np.maximum(scene[30:94, 30:94], blob * 0.9)
    templates_in_scene.append(("blob", (62, 62)))

    # Add ring at position (180, 50)
    ring = create_template_image("ring", 64)
    scene[30:94, 160:224] = np.maximum(scene[30:94, 160:224], ring * 0.85)
    templates_in_scene.append(("ring", (192, 62)))

    # Add cross at position (120, 180)
    cross = create_template_image("cross", 64)
    scene[150:214, 100:164] = np.maximum(scene[150:214, 100:164], cross * 0.9)
    templates_in_scene.append(("cross", (132, 182)))

    return scene, templates_in_scene


def example_basic_template_matching():
    """Basic template matching workflow."""
    print("\n--- Basic Template Matching ---")

    # Create template library
    library = TemplateLibrary()

    # Add templates
    templates = {
        "blob": create_template_image("blob"),
        "ring": create_template_image("ring"),
        "cross": create_template_image("cross"),
        "corner": create_template_image("corner"),
    }

    print("Adding templates to library...")
    for name, image in templates.items():
        num_kp = library.add_template(image, name, metadata={"type": name})
        print(f"  {name}: {num_kp} keypoints")

    print(f"Library contains {len(library)} templates")

    # Create scene with some templates
    scene, expected = create_scene_with_templates()
    print(f"\nScene contains templates at:")
    for name, pos in expected:
        print(f"  {name} at {pos}")

    # Find matches
    print("\nSearching for templates...")
    matches = library.find_matches(
        scene,
        min_matches=5,
        ratio_threshold=0.75
    )

    print(f"Found {len(matches)} template matches:")
    for match in matches:
        print(f"  {match.template_name}: "
              f"{match.num_matches} matches, "
              f"confidence={match.confidence:.4f}")

    return len(matches)


def example_keypoint_ratio():
    """Using keypoint_ratio for efficiency."""
    print("\n--- Keypoint Ratio Example ---")

    # Create library with small templates
    library = TemplateLibrary()
    for name in ["blob", "ring", "cross"]:
        library.add_template(create_template_image(name, size=48), name)

    scene, _ = create_scene_with_templates(512)

    # Without keypoint ratio
    print("Without keypoint_ratio:")
    sift = SIFT()
    kp_all, _ = sift.detect_and_compute(scene)
    print(f"  Query image keypoints: {len(kp_all)}")
    matches_all = library.find_matches(scene, min_matches=3)
    print(f"  Matches found: {len(matches_all)}")

    # With keypoint ratio
    print("\nWith keypoint_ratio=2.0:")
    matches_limited = library.find_matches(
        scene,
        min_matches=3,
        keypoint_ratio=2.0
    )
    print(f"  Query keypoints limited based on template size")
    print(f"  Matches found: {len(matches_limited)}")


def example_custom_config():
    """Template library with custom SIFT configuration."""
    print("\n--- Custom Configuration ---")

    # High precision config for template matching
    config = SIFTConfig(
        scales_per_octave=4,
        contrast_threshold=0.02,
        edge_threshold=8.0
    )

    library = TemplateLibrary(config=config)
    print(f"Library configuration:")
    print(f"  scales_per_octave: {config.scales_per_octave}")
    print(f"  contrast_threshold: {config.contrast_threshold}")
    print(f"  edge_threshold: {config.edge_threshold}")

    # Add templates
    for name in ["blob", "ring"]:
        library.add_template(create_template_image(name), name)

    print(f"Added {len(library)} templates")


def example_save_load():
    """Saving and loading template library."""
    print("\n--- Save/Load Library ---")

    import tempfile

    # Create and populate library
    library = TemplateLibrary()
    for name in ["blob", "ring", "cross"]:
        library.add_template(
            create_template_image(name),
            name,
            metadata={"created": "example"}
        )

    print(f"Created library with {len(library)} templates")

    # Save to temporary file
    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
        save_path = f.name

    library.save(save_path)
    print(f"Saved library to: {save_path}")

    # Load into new library
    loaded_library = TemplateLibrary.from_file(save_path)
    print(f"Loaded library with {len(loaded_library)} templates")
    print(f"Templates: {loaded_library.template_names}")

    # Clean up
    os.unlink(save_path)
    print("Cleaned up temporary file")


def example_template_info():
    """Getting information about templates."""
    print("\n--- Template Information ---")

    library = TemplateLibrary()

    blob = create_template_image("blob", size=80)
    ring = create_template_image("ring", size=60)

    library.add_template(blob, "large_blob", metadata={"scale": "large"})
    library.add_template(ring, "small_ring", metadata={"scale": "small"})

    print("Template details:")
    for name in library.template_names:
        info = library.get_template_info(name)
        print(f"  {name}:")
        print(f"    Keypoints: {info['num_keypoints']}")
        print(f"    Image shape: {info['image_shape']}")
        print(f"    Metadata: {info['metadata']}")


def main():
    print("=" * 60)
    print("SIFT Template Matching Example")
    print("=" * 60)

    example_basic_template_matching()
    example_keypoint_ratio()
    example_custom_config()
    example_template_info()
    example_save_load()

    print("\n" + "=" * 60)
    print("Example completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
