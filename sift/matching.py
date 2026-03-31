"""
SIFT Feature Matching Module

Provides algorithms for matching SIFT descriptors between images:
1. Brute-force matching: Compare all descriptors using L2 distance
2. Ratio test (Lowe's ratio): Reject ambiguous matches
3. Cross-check: Keep only mutual best matches

These matching strategies help filter out false matches and
improve matching accuracy.
"""

import numpy as np
from typing import List, Tuple, Optional
from .config import Match


def compute_distances(
    descriptors1: np.ndarray,
    descriptors2: np.ndarray
) -> np.ndarray:
    """
    Compute L2 distances between all pairs of descriptors.

    Uses vectorized computation for efficiency:
    ||a - b||² = ||a||² + ||b||² - 2<a,b>

    Args:
        descriptors1: First set of descriptors, shape (N, D)
        descriptors2: Second set of descriptors, shape (M, D)

    Returns:
        Distance matrix, shape (N, M)
    """
    # Compute squared norms
    sq_norm1 = np.sum(descriptors1 ** 2, axis=1, keepdims=True)  # (N, 1)
    sq_norm2 = np.sum(descriptors2 ** 2, axis=1, keepdims=True)  # (M, 1)

    # Compute dot products
    dot_product = descriptors1 @ descriptors2.T  # (N, M)

    # Compute squared distances
    sq_distances = sq_norm1 + sq_norm2.T - 2 * dot_product

    # Clamp negative values (numerical errors)
    sq_distances = np.maximum(sq_distances, 0)

    # Return L2 distances
    return np.sqrt(sq_distances)


def brute_force_match(
    descriptors1: np.ndarray,
    descriptors2: np.ndarray
) -> List[Tuple[int, int, float]]:
    """
    Find the best match for each descriptor in descriptors1.

    For each descriptor in the first set, finds the closest
    descriptor in the second set using L2 distance.

    Args:
        descriptors1: Query descriptors, shape (N, D)
        descriptors2: Training descriptors, shape (M, D)

    Returns:
        List of (query_idx, train_idx, distance) tuples
    """
    if len(descriptors1) == 0 or len(descriptors2) == 0:
        return []

    distances = compute_distances(descriptors1, descriptors2)

    matches = []
    for i in range(len(descriptors1)):
        best_idx = np.argmin(distances[i])
        best_dist = distances[i, best_idx]
        matches.append((i, best_idx, best_dist))

    return matches


def knn_match(
    descriptors1: np.ndarray,
    descriptors2: np.ndarray,
    k: int = 2
) -> List[List[Tuple[int, int, float]]]:
    """
    Find the k best matches for each descriptor in descriptors1.

    Args:
        descriptors1: Query descriptors, shape (N, D)
        descriptors2: Training descriptors, shape (M, D)
        k: Number of best matches to return

    Returns:
        List of lists, where each inner list contains k (query_idx, train_idx, distance) tuples
    """
    if len(descriptors1) == 0 or len(descriptors2) == 0:
        return []

    distances = compute_distances(descriptors1, descriptors2)

    # Limit k to number of available descriptors
    k = min(k, len(descriptors2))

    matches = []
    for i in range(len(descriptors1)):
        # Get indices of k smallest distances
        k_best_idx = np.argpartition(distances[i], k)[:k]
        # Sort them by distance
        k_best_idx = k_best_idx[np.argsort(distances[i, k_best_idx])]

        query_matches = [(i, int(idx), distances[i, idx]) for idx in k_best_idx]
        matches.append(query_matches)

    return matches


def ratio_test(
    knn_matches: List[List[Tuple[int, int, float]]],
    ratio_threshold: float = 0.75
) -> List[Tuple[int, int, float]]:
    """
    Apply Lowe's ratio test to filter matches.

    A match is kept only if the distance to the best match is
    significantly smaller than the distance to the second-best match.
    This filters out ambiguous matches.

    Ratio test: d1 / d2 < ratio_threshold

    Args:
        knn_matches: List of k-nearest matches for each query descriptor
        ratio_threshold: Maximum ratio of d1/d2 (default 0.75)

    Returns:
        List of (query_idx, train_idx, distance) tuples that pass the test
    """
    good_matches = []

    for query_matches in knn_matches:
        if len(query_matches) < 2:
            continue

        best = query_matches[0]
        second_best = query_matches[1]

        # Avoid division by zero
        if second_best[2] < 1e-10:
            continue

        ratio = best[2] / second_best[2]

        if ratio < ratio_threshold:
            good_matches.append(best)

    return good_matches


def cross_check_matches(
    matches_12: List[Tuple[int, int, float]],
    matches_21: List[Tuple[int, int, float]]
) -> List[Tuple[int, int, float]]:
    """
    Keep only mutual best matches (cross-check).

    A match (i, j) is kept only if j's best match is also i.
    This is more strict than just finding best matches in one direction.

    Args:
        matches_12: Matches from descriptors1 to descriptors2
        matches_21: Matches from descriptors2 to descriptors1

    Returns:
        List of cross-checked matches
    """
    # Build lookup: train_idx -> query_idx for matches_21
    reverse_lookup = {m[0]: m[1] for m in matches_21}

    cross_checked = []
    for query_idx, train_idx, distance in matches_12:
        # Check if the reverse match points back
        if train_idx in reverse_lookup and reverse_lookup[train_idx] == query_idx:
            cross_checked.append((query_idx, train_idx, distance))

    return cross_checked


def match_descriptors(
    descriptors1: np.ndarray,
    descriptors2: np.ndarray,
    ratio_threshold: float = 0.75,
    cross_check: bool = False
) -> List[Match]:
    """
    Match descriptors between two sets with filtering.

    Applies Lowe's ratio test and optionally cross-checking
    to filter out unreliable matches.

    Args:
        descriptors1: Query descriptors, shape (N, D)
        descriptors2: Training descriptors, shape (M, D)
        ratio_threshold: Ratio test threshold (default 0.75)
        cross_check: Whether to apply cross-check filtering

    Returns:
        List of Match objects
    """
    if len(descriptors1) == 0 or len(descriptors2) == 0:
        return []

    # Get k=2 nearest neighbors for ratio test
    knn_matches = knn_match(descriptors1, descriptors2, k=2)

    # Apply ratio test
    good_matches = ratio_test(knn_matches, ratio_threshold)

    # Optionally apply cross-check
    if cross_check:
        # Match in reverse direction
        knn_matches_21 = knn_match(descriptors2, descriptors1, k=2)
        good_matches_21 = ratio_test(knn_matches_21, ratio_threshold)

        # Cross-check
        good_matches = cross_check_matches(good_matches, good_matches_21)

    # Convert to Match objects
    return [Match(query_idx=m[0], train_idx=m[1], distance=m[2])
            for m in good_matches]


def filter_matches_by_distance(
    matches: List[Match],
    max_distance: float
) -> List[Match]:
    """
    Filter matches by maximum distance.

    Args:
        matches: List of matches
        max_distance: Maximum allowed distance

    Returns:
        Filtered list of matches
    """
    return [m for m in matches if m.distance <= max_distance]


def sort_matches_by_distance(matches: List[Match]) -> List[Match]:
    """
    Sort matches by distance (best first).

    Args:
        matches: List of matches

    Returns:
        Sorted list of matches
    """
    return sorted(matches, key=lambda m: m.distance)


def compute_match_score(matches: List[Match]) -> float:
    """
    Compute an overall matching score.

    Uses the sum of inverse distances, normalized by number of matches.
    Higher score = better matching.

    Args:
        matches: List of matches

    Returns:
        Matching score
    """
    if len(matches) == 0:
        return 0.0

    # Sum of inverse distances (add small epsilon to avoid division by zero)
    inverse_sum = sum(1.0 / (m.distance + 1e-6) for m in matches)

    # Normalize by number of matches
    return inverse_sum / len(matches)
