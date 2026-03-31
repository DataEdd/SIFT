"""
SIFT Utility Modules

Provides helper functions for:
- Image I/O (loading and saving images)
- Visualization (drawing keypoints, matches)
"""

from .io import load_image, save_image
from .visualization import (
    draw_keypoints,
    draw_matches,
    plot_scale_space,
    plot_dog_pyramid
)

__all__ = [
    'load_image',
    'save_image',
    'draw_keypoints',
    'draw_matches',
    'plot_scale_space',
    'plot_dog_pyramid'
]
