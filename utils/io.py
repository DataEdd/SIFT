"""
SIFT Image I/O Utilities

Provides functions for loading and saving images using PIL/Pillow.
Handles various image formats and color modes.
"""

import numpy as np
from pathlib import Path
from typing import Optional, Union


def load_image(
    path: Union[str, Path],
    grayscale: bool = False
) -> np.ndarray:
    """
    Load an image from file.

    Args:
        path: Path to the image file
        grayscale: If True, convert to grayscale

    Returns:
        Image as numpy array:
        - Grayscale: shape (H, W), dtype float64, range [0, 1]
        - Color: shape (H, W, 3), dtype float64, range [0, 1]
    """
    from PIL import Image

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    # Load image
    img = Image.open(path)

    # Convert mode if needed
    if grayscale:
        img = img.convert('L')
    elif img.mode == 'RGBA':
        img = img.convert('RGB')
    elif img.mode not in ('L', 'RGB'):
        img = img.convert('RGB')

    # Convert to numpy array and normalize
    arr = np.array(img, dtype=np.float64)
    arr = arr / 255.0

    return arr


def save_image(
    image: np.ndarray,
    path: Union[str, Path],
    normalize: bool = True
) -> None:
    """
    Save an image to file.

    Args:
        image: Image as numpy array
        path: Output path (extension determines format)
        normalize: If True and image is float, scale to [0, 255]
    """
    from PIL import Image

    path = Path(path)

    # Convert to uint8
    if image.dtype == np.float64 or image.dtype == np.float32:
        if normalize:
            # Handle both [0, 1] and [0, 255] ranges
            if image.max() <= 1.0:
                image = (image * 255).clip(0, 255)
            else:
                image = image.clip(0, 255)
        image = image.astype(np.uint8)

    # Create PIL image
    if image.ndim == 2:
        pil_img = Image.fromarray(image, mode='L')
    elif image.ndim == 3 and image.shape[2] == 3:
        pil_img = Image.fromarray(image, mode='RGB')
    elif image.ndim == 3 and image.shape[2] == 4:
        pil_img = Image.fromarray(image, mode='RGBA')
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    # Create parent directory if needed
    path.parent.mkdir(parents=True, exist_ok=True)

    # Save
    pil_img.save(path)


def load_images_from_folder(
    folder_path: Union[str, Path],
    extensions: tuple = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff'),
    grayscale: bool = False
) -> dict:
    """
    Load all images from a folder.

    Args:
        folder_path: Path to folder
        extensions: Valid image extensions
        grayscale: If True, convert all to grayscale

    Returns:
        Dictionary mapping filename (without extension) to image array
    """
    folder = Path(folder_path)
    if not folder.is_dir():
        raise ValueError(f"Not a directory: {folder_path}")

    images = {}
    for path in folder.iterdir():
        if path.suffix.lower() in extensions:
            try:
                images[path.stem] = load_image(path, grayscale=grayscale)
            except Exception as e:
                print(f"Warning: Failed to load {path}: {e}")

    return images
