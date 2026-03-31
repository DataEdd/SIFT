"""
SIFT Template Library Module

Provides a database for storing and matching against multiple template images.
Useful for detecting known objects, logos, patterns, etc.

Features:
- Add templates individually or from a folder
- Match query images against all templates
- Limit query keypoints based on template size (keypoint_ratio)
- Save/load library for persistence
"""

import numpy as np
import pickle
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from .config import SIFTConfig, Keypoint, Match
from .sift import SIFT
from .matching import match_descriptors, compute_match_score


@dataclass
class TemplateMatch:
    """
    Represents a match between a query image and a template.

    Attributes:
        template_name: Name/ID of the matched template
        num_matches: Number of matching keypoints
        confidence: Matching confidence score (higher = better)
        matches: List of Match objects
        query_keypoints: Keypoints from query that matched
        template_keypoints: Keypoints from template that matched
        metadata: Optional metadata stored with the template
    """
    template_name: str
    num_matches: int
    confidence: float
    matches: List[Match]
    query_keypoints: List[Keypoint]
    template_keypoints: List[Keypoint]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Template:
    """
    Internal representation of a stored template.
    """
    name: str
    keypoints: List[Keypoint]
    descriptors: np.ndarray
    image_shape: Tuple[int, int]
    metadata: Dict[str, Any] = field(default_factory=dict)


class TemplateLibrary:
    """
    Database of template images for multi-template matching.

    Usage:
        library = TemplateLibrary()
        library.add_template(logo_image, "company_logo")
        library.add_templates_from_folder("./templates/")

        matches = library.find_matches(query_image)
        for match in matches:
            print(f"Found {match.template_name} with {match.num_matches} matches")

        library.save("my_library.pkl")
    """

    def __init__(self, config: Optional[SIFTConfig] = None):
        """
        Initialize the template library.

        Args:
            config: SIFT configuration to use for feature extraction.
                   If None, uses default configuration.
        """
        self._config = config if config is not None else SIFTConfig()
        self._sift = SIFT(self._config)
        self._templates: Dict[str, Template] = {}

    @property
    def config(self) -> SIFTConfig:
        """Get the SIFT configuration used by this library."""
        return self._config

    @property
    def template_names(self) -> List[str]:
        """Get list of all template names in the library."""
        return list(self._templates.keys())

    def __len__(self) -> int:
        """Get number of templates in the library."""
        return len(self._templates)

    def __contains__(self, name: str) -> bool:
        """Check if a template exists in the library."""
        return name in self._templates

    def add_template(
        self,
        image: np.ndarray,
        name: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> int:
        """
        Add a template image to the library.

        Args:
            image: Template image (grayscale or color)
            name: Unique identifier for this template
            metadata: Optional metadata to store with the template

        Returns:
            Number of keypoints detected in the template

        Raises:
            ValueError: If a template with this name already exists
        """
        if name in self._templates:
            raise ValueError(f"Template '{name}' already exists. "
                           f"Use remove_template() first or choose a different name.")

        # Extract features
        keypoints, descriptors = self._sift.detect_and_compute(image)

        # Get image shape (handle both grayscale and color)
        if image.ndim == 2:
            image_shape = image.shape
        else:
            image_shape = image.shape[:2]

        # Create template
        template = Template(
            name=name,
            keypoints=keypoints,
            descriptors=descriptors,
            image_shape=image_shape,
            metadata=metadata if metadata is not None else {}
        )

        self._templates[name] = template
        return len(keypoints)

    def add_templates_from_folder(
        self,
        folder_path: str,
        extensions: Tuple[str, ...] = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff'),
        recursive: bool = False
    ) -> Dict[str, int]:
        """
        Add all images from a folder as templates.

        Template names are derived from filenames (without extension).

        Args:
            folder_path: Path to folder containing template images
            extensions: Tuple of valid image extensions
            recursive: Whether to search subdirectories

        Returns:
            Dictionary mapping template names to number of keypoints
        """
        from .utils.io import load_image

        folder = Path(folder_path)
        if not folder.is_dir():
            raise ValueError(f"Not a directory: {folder_path}")

        results = {}
        pattern = '**/*' if recursive else '*'

        for image_path in folder.glob(pattern):
            if image_path.suffix.lower() in extensions:
                # Use relative path as template name (without extension)
                if recursive:
                    name = str(image_path.relative_to(folder).with_suffix(''))
                else:
                    name = image_path.stem

                try:
                    image = load_image(str(image_path))
                    num_keypoints = self.add_template(
                        image,
                        name,
                        metadata={'source_path': str(image_path)}
                    )
                    results[name] = num_keypoints
                except Exception as e:
                    print(f"Warning: Failed to load {image_path}: {e}")

        return results

    def remove_template(self, name: str) -> bool:
        """
        Remove a template from the library.

        Args:
            name: Template name to remove

        Returns:
            True if template was removed, False if not found
        """
        if name in self._templates:
            del self._templates[name]
            return True
        return False

    def get_template_info(self, name: str) -> Optional[Dict[str, Any]]:
        """
        Get information about a template.

        Args:
            name: Template name

        Returns:
            Dictionary with template info, or None if not found
        """
        if name not in self._templates:
            return None

        template = self._templates[name]
        return {
            'name': template.name,
            'num_keypoints': len(template.keypoints),
            'image_shape': template.image_shape,
            'metadata': template.metadata
        }

    def find_matches(
        self,
        query_image: np.ndarray,
        min_matches: int = 10,
        ratio_threshold: float = 0.75,
        keypoint_ratio: Optional[float] = None
    ) -> List[TemplateMatch]:
        """
        Find all matching templates in a query image.

        Args:
            query_image: Image to search for templates
            min_matches: Minimum number of matches required (default 10)
            ratio_threshold: Lowe's ratio test threshold (default 0.75)
            keypoint_ratio: If set, limits query keypoints based on template size.
                           E.g., keypoint_ratio=2.0 means query will have at most
                           2x the keypoints of the largest template.

        Returns:
            List of TemplateMatch objects, sorted by confidence (best first)
        """
        if len(self._templates) == 0:
            return []

        # Determine max keypoints for query
        max_query_keypoints = None
        if keypoint_ratio is not None:
            # Find the template with most keypoints
            max_template_kps = max(
                len(t.keypoints) for t in self._templates.values()
            )
            max_query_keypoints = int(max_template_kps * keypoint_ratio)

        # Create SIFT with keypoint limit if needed
        if max_query_keypoints is not None:
            query_sift = self._sift.with_config(max_keypoints=max_query_keypoints)
        else:
            query_sift = self._sift

        # Extract query features
        query_keypoints, query_descriptors = query_sift.detect_and_compute(query_image)

        if len(query_keypoints) == 0:
            return []

        # Match against each template
        results = []

        for template in self._templates.values():
            if len(template.keypoints) == 0:
                continue

            # Match descriptors
            matches = match_descriptors(
                query_descriptors,
                template.descriptors,
                ratio_threshold=ratio_threshold,
                cross_check=False
            )

            # Filter by minimum matches
            if len(matches) < min_matches:
                continue

            # Compute confidence score
            confidence = compute_match_score(matches)

            # Get matched keypoints
            matched_query_kps = [query_keypoints[m.query_idx] for m in matches]
            matched_template_kps = [template.keypoints[m.train_idx] for m in matches]

            result = TemplateMatch(
                template_name=template.name,
                num_matches=len(matches),
                confidence=confidence,
                matches=matches,
                query_keypoints=matched_query_kps,
                template_keypoints=matched_template_kps,
                metadata=template.metadata
            )
            results.append(result)

        # Sort by confidence (highest first)
        results.sort(key=lambda x: x.confidence, reverse=True)

        return results

    def find_best_match(
        self,
        query_image: np.ndarray,
        min_matches: int = 10,
        ratio_threshold: float = 0.75,
        keypoint_ratio: Optional[float] = None
    ) -> Optional[TemplateMatch]:
        """
        Find the single best matching template.

        Args:
            query_image: Image to search for templates
            min_matches: Minimum number of matches required
            ratio_threshold: Lowe's ratio test threshold
            keypoint_ratio: Limit query keypoints based on template size

        Returns:
            Best TemplateMatch, or None if no match found
        """
        matches = self.find_matches(
            query_image,
            min_matches=min_matches,
            ratio_threshold=ratio_threshold,
            keypoint_ratio=keypoint_ratio
        )

        return matches[0] if matches else None

    def save(self, filepath: str) -> None:
        """
        Save the template library to a file.

        Args:
            filepath: Path to save the library (typically .pkl)
        """
        data = {
            'config': self._config,
            'templates': self._templates
        }

        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

    def load(self, filepath: str) -> None:
        """
        Load a template library from a file.

        Note: This replaces the current library contents.

        Args:
            filepath: Path to the saved library
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        self._config = data['config']
        self._sift = SIFT(self._config)
        self._templates = data['templates']

    @classmethod
    def from_file(cls, filepath: str) -> 'TemplateLibrary':
        """
        Create a TemplateLibrary by loading from a file.

        Args:
            filepath: Path to the saved library

        Returns:
            Loaded TemplateLibrary
        """
        library = cls()
        library.load(filepath)
        return library

    def clear(self) -> None:
        """Remove all templates from the library."""
        self._templates.clear()
