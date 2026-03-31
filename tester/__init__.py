"""
SIFT Tester Module

Contains image processing utilities and test cases for SIFT-based detection.
Includes adaptive thresholding for handling varying illumination conditions.
"""

from .thresholding import (
    adaptive_gaussian_threshold,
    adaptive_mean_threshold,
    otsu_threshold,
    preprocess_for_detection
)
from .sudoku_detector import SudokuDetector

__all__ = [
    'adaptive_gaussian_threshold',
    'adaptive_mean_threshold',
    'otsu_threshold',
    'preprocess_for_detection',
    'SudokuDetector'
]
