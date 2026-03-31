"""
Sudoku Puzzle Detector using SIFT

Uses SIFT template matching to locate sudoku puzzles in images.
Combines adaptive thresholding with SIFT feature matching to handle
varying illumination conditions.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import sys
import os

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sift import SIFT, SIFTConfig, TemplateLibrary
from sift.config import Keypoint, Match
from .thresholding import adaptive_gaussian_threshold, preprocess_for_detection


@dataclass
class DetectionResult:
    """Result of puzzle detection."""
    found: bool
    confidence: float
    num_matches: int
    corners: Optional[np.ndarray]  # 4x2 array of corner points
    homography: Optional[np.ndarray]  # 3x3 transformation matrix
    matched_keypoints: List[Tuple[Keypoint, Keypoint]]


class SudokuDetector:
    """
    Detects sudoku puzzles in images using SIFT feature matching.

    Uses an empty sudoku template to find puzzles in query images.
    Handles varying illumination through adaptive thresholding.

    Usage:
        detector = SudokuDetector()
        detector.load_template("empty_sudoku.png")

        result = detector.detect("sudoku_photo.jpg")
        if result.found:
            print(f"Found puzzle with {result.num_matches} matches")
            print(f"Corners: {result.corners}")
    """

    def __init__(self, config: Optional[SIFTConfig] = None):
        """
        Initialize the sudoku detector.

        Args:
            config: Optional SIFT configuration. If None, uses optimized
                   settings for document/puzzle detection.
        """
        if config is None:
            # Optimized config for puzzle/document detection
            # Lower contrast threshold for clean grid lines
            # Higher edge threshold to keep line intersections
            config = SIFTConfig(
                sigma_initial=1.6,
                scales_per_octave=3,
                contrast_threshold=0.01,  # Lower for clean images
                edge_threshold=15.0,      # Higher to keep grid corners
                upscale_first_octave=False  # Template is already large
            )

        self._config = config
        self._sift = SIFT(config)
        self._template_keypoints = None
        self._template_descriptors = None
        self._template_shape = None
        self._template_corners = None

    def load_template(
        self,
        template_path: str,
        use_adaptive_threshold: bool = False,
        block_size: int = 11,
        c: float = 0.02
    ) -> int:
        """
        Load an empty sudoku template image.

        Args:
            template_path: Path to template image (empty sudoku grid)
            use_adaptive_threshold: Whether to apply adaptive thresholding.
                                   Default False - clean templates don't need it.
            block_size: Block size for adaptive thresholding
            c: Constant for adaptive thresholding (use small values for clean images)

        Returns:
            Number of keypoints detected in template
        """
        from utils.io import load_image

        # Load template
        template = load_image(template_path, grayscale=True)

        # Optionally apply adaptive thresholding
        # For clean digital templates, this is usually not needed
        if use_adaptive_threshold:
            template = preprocess_for_detection(
                template,
                method='adaptive_gaussian',
                block_size=block_size,
                c=c
            )

        self._template_shape = template.shape

        # Define template corners (for homography)
        h, w = template.shape
        self._template_corners = np.array([
            [0, 0],
            [w, 0],
            [w, h],
            [0, h]
        ], dtype=np.float64)

        # Extract SIFT features
        self._template_keypoints, self._template_descriptors = \
            self._sift.detect_and_compute(template)

        return len(self._template_keypoints)

    def load_template_from_array(
        self,
        template: np.ndarray,
        use_adaptive_threshold: bool = True,
        block_size: int = 11,
        c: float = 2.0
    ) -> int:
        """
        Load template from numpy array.

        Args:
            template: Template image as numpy array
            use_adaptive_threshold: Whether to apply adaptive thresholding
            block_size: Block size for adaptive thresholding
            c: Constant for adaptive thresholding

        Returns:
            Number of keypoints detected
        """
        if use_adaptive_threshold:
            template = preprocess_for_detection(
                template,
                method='adaptive_gaussian',
                block_size=block_size,
                c=c
            )

        self._template_shape = template.shape[:2]

        h, w = self._template_shape
        self._template_corners = np.array([
            [0, 0],
            [w, 0],
            [w, h],
            [0, h]
        ], dtype=np.float64)

        self._template_keypoints, self._template_descriptors = \
            self._sift.detect_and_compute(template)

        return len(self._template_keypoints)

    def detect(
        self,
        image_path: str,
        use_adaptive_threshold: bool = False,
        block_size: int = 11,
        c: float = 0.02,
        min_matches: int = 10,
        ratio_threshold: float = 0.85
    ) -> DetectionResult:
        """
        Detect sudoku puzzle in an image.

        Args:
            image_path: Path to query image
            use_adaptive_threshold: Whether to apply adaptive thresholding.
                                   Default False - photos usually have good contrast.
            block_size: Block size for adaptive thresholding
            c: Constant for adaptive thresholding (use small values like 0.02
               for normalized [0,1] images)
            min_matches: Minimum matches required for detection
            ratio_threshold: Lowe's ratio test threshold

        Returns:
            DetectionResult with detection information
        """
        from utils.io import load_image

        image = load_image(image_path, grayscale=True)
        return self.detect_from_array(
            image,
            use_adaptive_threshold=use_adaptive_threshold,
            block_size=block_size,
            c=c,
            min_matches=min_matches,
            ratio_threshold=ratio_threshold
        )

    def detect_from_array(
        self,
        image: np.ndarray,
        use_adaptive_threshold: bool = False,
        block_size: int = 11,
        c: float = 0.02,
        min_matches: int = 10,
        ratio_threshold: float = 0.85
    ) -> DetectionResult:
        """
        Detect sudoku puzzle in a numpy array image.

        Args:
            image: Query image as numpy array
            use_adaptive_threshold: Whether to apply adaptive thresholding.
                                   Default False - photos usually have good contrast.
            block_size: Block size for adaptive thresholding
            c: Constant for adaptive thresholding (use small values like 0.02
               for normalized [0,1] images)
            min_matches: Minimum matches required for detection
            ratio_threshold: Lowe's ratio test threshold

        Returns:
            DetectionResult with detection information
        """
        if self._template_keypoints is None:
            raise ValueError("No template loaded. Call load_template() first.")

        # Preprocess query image
        if use_adaptive_threshold:
            processed = preprocess_for_detection(
                image,
                method='adaptive_gaussian',
                block_size=block_size,
                c=c
            )
        else:
            from sift.preprocessing import to_grayscale, normalize
            processed = normalize(to_grayscale(image))

        # Extract SIFT features from query
        query_keypoints, query_descriptors = self._sift.detect_and_compute(processed)

        if len(query_keypoints) == 0:
            return DetectionResult(
                found=False,
                confidence=0.0,
                num_matches=0,
                corners=None,
                homography=None,
                matched_keypoints=[]
            )

        # Match features
        matches = self._sift.match(
            query_descriptors,
            self._template_descriptors,
            ratio_threshold=ratio_threshold
        )

        if len(matches) < min_matches:
            return DetectionResult(
                found=False,
                confidence=len(matches) / min_matches,
                num_matches=len(matches),
                corners=None,
                homography=None,
                matched_keypoints=[
                    (query_keypoints[m.query_idx], self._template_keypoints[m.train_idx])
                    for m in matches
                ]
            )

        # Get matched point coordinates
        src_pts = np.array([[query_keypoints[m.query_idx].x,
                            query_keypoints[m.query_idx].y] for m in matches])
        dst_pts = np.array([[self._template_keypoints[m.train_idx].x,
                            self._template_keypoints[m.train_idx].y] for m in matches])

        # Try to compute homography using RANSAC
        homography, inliers = self._compute_homography_ransac(src_pts, dst_pts)

        # Get corners - try homography first, fall back to bounding box
        if homography is not None:
            corners = self._transform_corners(homography)
            # Validate corners form a reasonable quadrilateral
            if not self._validate_corners(corners, image.shape):
                # Fall back to bounding box of matched points
                corners = self._compute_bounding_box(src_pts)
                homography = None
        else:
            # Use bounding box of matched points
            corners = self._compute_bounding_box(src_pts)

        # Compute confidence based on match count and distribution
        match_confidence = min(1.0, len(matches) / (min_matches * 2))
        if inliers is not None:
            inlier_ratio = np.sum(inliers) / len(matches)
            confidence = inlier_ratio * match_confidence
        else:
            confidence = match_confidence * 0.5  # Lower confidence for bounding box

        return DetectionResult(
            found=True,
            confidence=confidence,
            num_matches=len(matches),
            corners=corners,
            homography=homography,
            matched_keypoints=[
                (query_keypoints[m.query_idx], self._template_keypoints[m.train_idx])
                for m in matches
            ]
        )

    def _compute_homography_ransac(
        self,
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
        threshold: float = None,
        max_iterations: int = 2000
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Compute homography matrix using RANSAC.

        Args:
            src_pts: Source points (N, 2) - points in query image
            dst_pts: Destination points (N, 2) - points in template
            threshold: Inlier threshold in pixels (auto-computed if None)
            max_iterations: Maximum RANSAC iterations

        Returns:
            Tuple of (homography_matrix, inlier_mask) or (None, None)
        """
        if len(src_pts) < 4:
            return None, None

        n_points = len(src_pts)

        # Auto-compute threshold based on point spread
        if threshold is None:
            # Use percentage of image diagonal as threshold
            src_range = np.max(src_pts, axis=0) - np.min(src_pts, axis=0)
            threshold = max(5.0, np.linalg.norm(src_range) * 0.05)

        best_homography = None
        best_inliers = None
        best_inlier_count = 0

        for _ in range(max_iterations):
            # Randomly select 4 points
            indices = np.random.choice(n_points, 4, replace=False)
            src_sample = src_pts[indices]
            dst_sample = dst_pts[indices]

            # Check if points are not collinear (form a valid quadrilateral)
            if not self._check_valid_quadrilateral(src_sample):
                continue

            # Compute homography from 4 points
            H = self._compute_homography_normalized(src_sample, dst_sample)
            if H is None:
                continue

            # Check if homography is valid (not degenerate)
            if not self._is_valid_homography(H):
                continue

            # Count inliers
            inliers = self._count_inliers(H, src_pts, dst_pts, threshold)
            inlier_count = np.sum(inliers)

            if inlier_count > best_inlier_count:
                best_inlier_count = inlier_count
                best_homography = H
                best_inliers = inliers

                # Early termination if we have enough inliers
                if inlier_count > 0.7 * n_points:
                    break

        # Refine homography using all inliers
        if best_homography is not None and best_inlier_count >= 4:
            inlier_src = src_pts[best_inliers]
            inlier_dst = dst_pts[best_inliers]
            best_homography = self._compute_homography_normalized(inlier_src, inlier_dst)

        return best_homography, best_inliers

    def _check_valid_quadrilateral(self, pts: np.ndarray) -> bool:
        """Check if 4 points form a valid (non-degenerate) quadrilateral."""
        # Check area using cross product
        v1 = pts[1] - pts[0]
        v2 = pts[2] - pts[0]
        v3 = pts[3] - pts[0]

        area1 = abs(np.cross(v1, v2))
        area2 = abs(np.cross(v2, v3))

        # Minimum area threshold
        min_area = 100  # pixels squared
        return area1 > min_area and area2 > min_area

    def _is_valid_homography(self, H: np.ndarray) -> bool:
        """Check if homography matrix is valid (not degenerate)."""
        # Check determinant
        det = np.linalg.det(H)
        if abs(det) < 1e-10 or abs(det) > 1e10:
            return False

        # Check condition number
        try:
            cond = np.linalg.cond(H)
            if cond > 1e6:
                return False
        except:
            return False

        return True

    def _compute_bounding_box(self, pts: np.ndarray) -> np.ndarray:
        """
        Compute axis-aligned bounding box from points.

        Args:
            pts: Points (N, 2)

        Returns:
            4x2 array of corner points [top-left, top-right, bottom-right, bottom-left]
        """
        min_x, min_y = np.min(pts, axis=0)
        max_x, max_y = np.max(pts, axis=0)

        # Add margin (10% of size)
        margin_x = (max_x - min_x) * 0.1
        margin_y = (max_y - min_y) * 0.1

        return np.array([
            [min_x - margin_x, min_y - margin_y],  # top-left
            [max_x + margin_x, min_y - margin_y],  # top-right
            [max_x + margin_x, max_y + margin_y],  # bottom-right
            [min_x - margin_x, max_y + margin_y]   # bottom-left
        ])

    def _validate_corners(self, corners: np.ndarray, image_shape: Tuple[int, int]) -> bool:
        """
        Validate that corners form a reasonable quadrilateral within image bounds.

        Args:
            corners: 4x2 array of corner points
            image_shape: (height, width) of target image

        Returns:
            True if corners are valid
        """
        h, w = image_shape[:2]

        # Check all corners are within image bounds (with some margin)
        margin = max(h, w) * 0.1
        for corner in corners:
            if corner[0] < -margin or corner[0] > w + margin:
                return False
            if corner[1] < -margin or corner[1] > h + margin:
                return False

        # Check area is reasonable (not too small or too large)
        # Using shoelace formula for polygon area
        n = len(corners)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += corners[i][0] * corners[j][1]
            area -= corners[j][0] * corners[i][1]
        area = abs(area) / 2.0

        image_area = h * w
        min_area = image_area * 0.05  # At least 5% of image
        max_area = image_area * 2.0   # No more than 200% of image

        if area < min_area or area > max_area:
            return False

        # Check that corners form a convex quadrilateral
        # by checking all cross products have the same sign
        def cross_product_sign(p1, p2, p3):
            return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

        signs = []
        for i in range(4):
            cp = cross_product_sign(corners[i], corners[(i+1)%4], corners[(i+2)%4])
            signs.append(cp > 0)

        if not (all(signs) or not any(signs)):
            return False

        return True

    def _compute_homography_4pt(
        self,
        src: np.ndarray,
        dst: np.ndarray
    ) -> Optional[np.ndarray]:
        """Compute homography from exactly 4 point correspondences."""
        return self._compute_homography_normalized(src, dst)

    def _normalize_points(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Normalize points for numerical stability.

        Returns:
            Normalized points and transformation matrix T
        """
        centroid = np.mean(pts, axis=0)
        centered = pts - centroid
        mean_dist = np.mean(np.linalg.norm(centered, axis=1))

        if mean_dist < 1e-10:
            mean_dist = 1.0

        scale = np.sqrt(2) / mean_dist

        T = np.array([
            [scale, 0, -scale * centroid[0]],
            [0, scale, -scale * centroid[1]],
            [0, 0, 1]
        ])

        pts_homo = np.hstack([pts, np.ones((len(pts), 1))])
        pts_normalized = (T @ pts_homo.T).T
        pts_normalized = pts_normalized[:, :2]

        return pts_normalized, T

    def _compute_homography_normalized(
        self,
        src: np.ndarray,
        dst: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        Compute homography using normalized DLT for better numerical stability.

        Args:
            src: Source points (N, 2)
            dst: Destination points (N, 2)

        Returns:
            3x3 homography matrix or None
        """
        n = len(src)
        if n < 4:
            return None

        # Normalize points
        src_norm, T_src = self._normalize_points(src)
        dst_norm, T_dst = self._normalize_points(dst)

        # Build the matrix A for Ah = 0
        A = []
        for i in range(n):
            x, y = src_norm[i]
            u, v = dst_norm[i]
            A.append([-x, -y, -1, 0, 0, 0, u*x, u*y, u])
            A.append([0, 0, 0, -x, -y, -1, v*x, v*y, v])

        A = np.array(A)

        # Solve using SVD
        try:
            _, _, Vh = np.linalg.svd(A)
            H_norm = Vh[-1].reshape(3, 3)

            # Denormalize: H = T_dst^-1 @ H_norm @ T_src
            H = np.linalg.inv(T_dst) @ H_norm @ T_src

            # Normalize so H[2,2] = 1
            if abs(H[2, 2]) > 1e-10:
                H = H / H[2, 2]
            return H
        except np.linalg.LinAlgError:
            return None

    def _compute_homography_dlt(
        self,
        src: np.ndarray,
        dst: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        Compute homography using Direct Linear Transform (DLT).
        Kept for backwards compatibility.
        """
        return self._compute_homography_normalized(src, dst)

    def _count_inliers(
        self,
        H: np.ndarray,
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
        threshold: float
    ) -> np.ndarray:
        """Count inliers for a homography."""
        # Transform source points
        n = len(src_pts)
        src_homo = np.hstack([src_pts, np.ones((n, 1))])
        projected = (H @ src_homo.T).T
        projected = projected[:, :2] / projected[:, 2:3]

        # Compute distances
        distances = np.linalg.norm(projected - dst_pts, axis=1)

        return distances < threshold

    def _transform_corners(self, H: np.ndarray) -> np.ndarray:
        """Transform template corners using homography."""
        # Inverse homography (template -> query)
        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return self._template_corners.copy()

        corners_homo = np.hstack([self._template_corners, np.ones((4, 1))])
        transformed = (H_inv @ corners_homo.T).T
        transformed = transformed[:, :2] / transformed[:, 2:3]

        return transformed

    def draw_detection(
        self,
        image: np.ndarray,
        result: DetectionResult,
        line_color: Tuple[int, int, int] = (0, 255, 0),
        line_thickness: int = 3,
        draw_matches: bool = False,
        match_color: Tuple[int, int, int] = (255, 0, 0)
    ) -> np.ndarray:
        """
        Draw detection result on image.

        Args:
            image: Original image (grayscale or color)
            result: DetectionResult from detect()
            line_color: BGR color for border lines (default green)
            line_thickness: Thickness of border lines
            draw_matches: Whether to draw matched keypoints
            match_color: BGR color for match points (default red)

        Returns:
            Image with detection visualization drawn
        """
        # Convert to color if grayscale
        if len(image.shape) == 2:
            # Handle normalized [0,1] images
            if image.max() <= 1.0:
                vis_image = (image * 255).astype(np.uint8)
            else:
                vis_image = image.astype(np.uint8)
            vis_image = np.stack([vis_image] * 3, axis=-1)
        else:
            if image.max() <= 1.0:
                vis_image = (image * 255).astype(np.uint8)
            else:
                vis_image = image.astype(np.uint8).copy()

        if not result.found or result.corners is None:
            return vis_image

        # Draw the quadrilateral border
        corners = result.corners.astype(np.int32)
        for i in range(4):
            pt1 = tuple(corners[i])
            pt2 = tuple(corners[(i + 1) % 4])
            self._draw_line(vis_image, pt1, pt2, line_color, line_thickness)

        # Optionally draw matched keypoints
        if draw_matches and result.matched_keypoints:
            for query_kp, _ in result.matched_keypoints:
                x, y = int(query_kp.x), int(query_kp.y)
                self._draw_circle(vis_image, (x, y), 5, match_color, -1)

        return vis_image

    def _draw_line(
        self,
        image: np.ndarray,
        pt1: Tuple[int, int],
        pt2: Tuple[int, int],
        color: Tuple[int, int, int],
        thickness: int
    ) -> None:
        """Draw a line using Bresenham's algorithm (no OpenCV dependency)."""
        x0, y0 = pt1
        x1, y1 = pt2
        h, w = image.shape[:2]

        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy

        while True:
            # Draw thick point
            for tx in range(-thickness // 2, thickness // 2 + 1):
                for ty in range(-thickness // 2, thickness // 2 + 1):
                    px, py = x0 + tx, y0 + ty
                    if 0 <= px < w and 0 <= py < h:
                        image[py, px] = color

            if x0 == x1 and y0 == y1:
                break

            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

    def _draw_circle(
        self,
        image: np.ndarray,
        center: Tuple[int, int],
        radius: int,
        color: Tuple[int, int, int],
        thickness: int
    ) -> None:
        """Draw a circle (filled if thickness=-1)."""
        cx, cy = center
        h, w = image.shape[:2]

        for y in range(cy - radius, cy + radius + 1):
            for x in range(cx - radius, cx + radius + 1):
                if 0 <= x < w and 0 <= y < h:
                    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
                    if thickness == -1:  # Filled
                        if dist <= radius:
                            image[y, x] = color
                    else:  # Outline
                        if abs(dist - radius) <= thickness / 2:
                            image[y, x] = color

    def detect_and_draw(
        self,
        image_path: str,
        output_path: Optional[str] = None,
        line_color: Tuple[int, int, int] = (0, 255, 0),
        line_thickness: int = 3,
        draw_matches: bool = False,
        match_color: Tuple[int, int, int] = (255, 0, 0),
        **detect_kwargs
    ) -> Tuple[DetectionResult, np.ndarray]:
        """
        Detect sudoku and draw borders on image.

        Args:
            image_path: Path to query image
            output_path: Optional path to save result image
            line_color: BGR color for border lines (default green)
            line_thickness: Thickness of border lines
            draw_matches: Whether to draw matched keypoints
            match_color: BGR color for match points (default red)
            **detect_kwargs: Arguments passed to detect()

        Returns:
            Tuple of (DetectionResult, visualization_image)
        """
        from utils.io import load_image, save_image

        # Load original image (color for visualization)
        image = load_image(image_path, grayscale=False)

        # Detect
        result = self.detect(image_path, **detect_kwargs)

        # Draw
        vis_image = self.draw_detection(
            image, result,
            line_color=line_color,
            line_thickness=line_thickness,
            draw_matches=draw_matches,
            match_color=match_color
        )

        # Save if requested
        if output_path:
            save_image(vis_image, output_path)

        return result, vis_image


def run_detection_test(save_output: bool = True, output_dir: Optional[str] = None):
    """
    Run a test detection on the example images.

    Args:
        save_output: Whether to save output images with borders drawn
        output_dir: Directory to save output images. Defaults to tester/output/
    """
    import os

    tester_dir = os.path.dirname(os.path.abspath(__file__))
    template_path = os.path.join(tester_dir, "empty_sudoku.png")

    if output_dir is None:
        output_dir = os.path.join(tester_dir, "output")

    print("=" * 60)
    print("Sudoku Detection Test")
    print("=" * 60)

    # Check if template exists
    if not os.path.exists(template_path):
        print(f"Template not found: {template_path}")
        return

    # Create output directory if saving
    if save_output:
        os.makedirs(output_dir, exist_ok=True)
        print(f"Output directory: {output_dir}")

    # Initialize detector
    detector = SudokuDetector()

    # Load template
    print(f"\nLoading template: {template_path}")
    num_kp = detector.load_template(template_path)
    print(f"Template keypoints: {num_kp}")

    # Test on example images
    example_images = [
        "sudoku_example_1.jpeg",
        "sudoku_example_2.jpeg",
        "sudoku_example_3.jpeg"
    ]

    for img_name in example_images:
        img_path = os.path.join(tester_dir, img_name)
        if not os.path.exists(img_path):
            print(f"\nSkipping {img_name} (not found)")
            continue

        print(f"\n--- Testing: {img_name} ---")

        # Determine output path
        if save_output:
            base_name = os.path.splitext(img_name)[0]
            output_path = os.path.join(output_dir, f"{base_name}_detected.png")
        else:
            output_path = None

        # Detect and draw
        result, vis_image = detector.detect_and_draw(
            img_path,
            output_path=output_path,
            draw_matches=True
        )

        print(f"Found: {result.found}")
        print(f"Confidence: {result.confidence:.2f}")
        print(f"Matches: {result.num_matches}")

        if result.corners is not None:
            print(f"Corners:")
            for i, corner in enumerate(result.corners):
                print(f"  {i}: ({corner[0]:.1f}, {corner[1]:.1f})")

        if output_path and result.found:
            print(f"Output saved: {output_path}")

    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)


if __name__ == "__main__":
    run_detection_test()
