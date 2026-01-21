"""
Feature matching module with ratio test and RANSAC-based outlier rejection.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from enum import Enum
import logging

from ..utils.logger import get_logger

logger = get_logger(__name__)


class MatcherType(Enum):
    """Supported matching methods."""
    BF = "brute_force"
    FLANN = "flann"


class FeatureMatcher:
    """
    Feature matcher with robust filtering techniques.
    Supports BFMatcher and FLANN-based matching.
    """
    
    def __init__(
        self,
        matcher_type: str = "flann",
        ratio_threshold: float = 0.7,  # Tightened from 0.75 for better matches
        ransac_reproj_threshold: float = 2.0,  # Tightened from 3.0 for stricter filtering
        ransac_confidence: float = 0.99,
        **kwargs
    ):
        """
        Initialize the feature matcher.
        
        Args:
            matcher_type: Matching method ('brute_force' or 'flann')
            ratio_threshold: Lowe's ratio test threshold (default: 0.75)
            ransac_reproj_threshold: RANSAC reprojection threshold in pixels
            ransac_confidence: RANSAC confidence level
            **kwargs: Additional parameters for the matcher
        """
        self.matcher_type = matcher_type.lower()
        self.ratio_threshold = ratio_threshold
        self.ransac_reproj_threshold = ransac_reproj_threshold
        self.ransac_confidence = ransac_confidence
        self.kwargs = kwargs
        
        self.matcher = None  # Will be created when descriptor type is known
        
        logger.info(
            f"Initialized {self.matcher_type.upper()} matcher with "
            f"ratio_threshold={ratio_threshold}"
        )
    
    def _create_matcher(self, descriptor_type: type):
        """
        Create the appropriate matcher based on descriptor type.
        
        Args:
            descriptor_type: Type of descriptors (np.float32 or np.uint8)
        """
        if self.matcher_type == "brute_force" or self.matcher_type == "bf":
            return self._create_bf_matcher(descriptor_type)
        elif self.matcher_type == "flann":
            return self._create_flann_matcher(descriptor_type)
        else:
            logger.warning(
                f"Unknown matcher type: {self.matcher_type}. "
                f"Using BFMatcher."
            )
            return self._create_bf_matcher(descriptor_type)
    
    def _create_bf_matcher(self, descriptor_type: type):
        """Create BFMatcher."""
        if descriptor_type == np.uint8:
            # Binary descriptors (ORB) - use Hamming distance
            norm_type = cv2.NORM_HAMMING
            logger.debug("Created BFMatcher with HAMMING distance")
        else:
            # Float descriptors (SIFT) - use L2 distance
            norm_type = cv2.NORM_L2
            logger.debug("Created BFMatcher with L2 distance")
        
        return cv2.BFMatcher(norm_type, crossCheck=False)
    
    def _create_flann_matcher(self, descriptor_type: type):
        """Create FLANN-based matcher."""
        if descriptor_type == np.uint8:
            # Binary descriptors (ORB) - use LSH
            FLANN_INDEX_LSH = 6
            index_params = dict(
                algorithm=FLANN_INDEX_LSH,
                table_number=self.kwargs.get('table_number', 6),
                key_size=self.kwargs.get('key_size', 12),
                multi_probe_level=self.kwargs.get('multi_probe_level', 1)
            )
            logger.debug("Created FLANN matcher with LSH for binary descriptors")
        else:
            # Float descriptors (SIFT) - use KDTree
            FLANN_INDEX_KDTREE = 1
            index_params = dict(
                algorithm=FLANN_INDEX_KDTREE,
                trees=self.kwargs.get('trees', 5)
            )
            logger.debug("Created FLANN matcher with KDTree for float descriptors")
        
        search_params = dict(
            checks=self.kwargs.get('checks', 50)
        )
        
        return cv2.FlannBasedMatcher(index_params, search_params)
    
    def match(
        self,
        descriptors1: np.ndarray,
        descriptors2: np.ndarray,
        keypoints1: List[cv2.KeyPoint],
        keypoints2: List[cv2.KeyPoint]
    ) -> Tuple[List[cv2.DMatch], np.ndarray, np.ndarray]:
        """
        Match features between two sets of descriptors with filtering.
        
        Args:
            descriptors1: Descriptors from first image
            descriptors2: Descriptors from second image
            keypoints1: Keypoints from first image
            keypoints2: Keypoints from second image
            
        Returns:
            Tuple of (good_matches, points1, points2):
            - good_matches: List of filtered DMatch objects
            - points1: Matched points from image1 (Nx2 array)
            - points2: Matched points from image2 (Nx2 array)
            
        Raises:
            ValueError: If descriptors are empty or invalid
        """
        # Validate inputs
        if descriptors1 is None or len(descriptors1) == 0:
            raise ValueError("descriptors1 is empty")
        if descriptors2 is None or len(descriptors2) == 0:
            raise ValueError("descriptors2 is empty")
        
        # Create matcher if not already created
        if self.matcher is None:
            self.matcher = self._create_matcher(descriptors1.dtype.type)
        
        # Perform kNN matching (k=2 for ratio test)
        try:
            matches = self.matcher.knnMatch(descriptors1, descriptors2, k=2)
        except Exception as e:
            logger.error(f"Matching failed: {e}")
            raise
        
        logger.info(f"Found {len(matches)} initial matches")
        
        # Apply Lowe's ratio test
        good_matches = self._apply_ratio_test(matches)
        
        if len(good_matches) == 0:
            logger.warning("No matches passed ratio test")
            return [], np.array([]), np.array([])
        
        logger.info(f"{len(good_matches)} matches passed ratio test")
        
        # Extract matched point coordinates
        points1 = np.float32([
            keypoints1[m.queryIdx].pt for m in good_matches
        ])
        points2 = np.float32([
            keypoints2[m.trainIdx].pt for m in good_matches
        ])
        
        # Apply RANSAC filtering using fundamental matrix
        good_matches, points1, points2 = self._apply_ransac(
            good_matches, points1, points2
        )
        
        logger.info(
            f"{len(good_matches)} matches after RANSAC filtering "
            f"(inlier ratio: {len(good_matches) / len(matches) * 100:.1f}%)"
        )
        
        return good_matches, points1, points2
    
    def _apply_ratio_test(
        self,
        matches: List[List[cv2.DMatch]]
    ) -> List[cv2.DMatch]:
        """
        Apply Lowe's ratio test to filter matches.
        
        Args:
            matches: List of match lists from kNN matching
            
        Returns:
            Filtered list of good matches
        """
        good_matches = []
        
        for match_pair in matches:
            # Need at least 2 matches for ratio test
            if len(match_pair) < 2:
                continue
            
            m, n = match_pair[0], match_pair[1]
            
            # Apply ratio test
            if m.distance < self.ratio_threshold * n.distance:
                good_matches.append(m)
        
        return good_matches
    
    def _apply_ransac(
        self,
        matches: List[cv2.DMatch],
        points1: np.ndarray,
        points2: np.ndarray
    ) -> Tuple[List[cv2.DMatch], np.ndarray, np.ndarray]:
        """
        Apply RANSAC to filter outliers using fundamental matrix.
        
        Args:
            matches: List of matches
            points1: Matched points from image1
            points2: Matched points from image2
            
        Returns:
            Tuple of (filtered_matches, filtered_points1, filtered_points2)
        """
        if len(matches) < 8:
            logger.warning(
                f"Not enough matches for RANSAC ({len(matches)} < 8). "
                f"Skipping RANSAC filtering."
            )
            return matches, points1, points2
        
        # Compute fundamental matrix with RANSAC
        F, mask = cv2.findFundamentalMat(
            points1,
            points2,
            cv2.FM_RANSAC,
            self.ransac_reproj_threshold,
            self.ransac_confidence
        )
        
        if mask is None:
            logger.warning("RANSAC failed, returning all matches")
            return matches, points1, points2
        
        # Filter matches based on inlier mask
        mask = mask.ravel().astype(bool)
        filtered_matches = [m for m, keep in zip(matches, mask) if keep]
        filtered_points1 = points1[mask]
        filtered_points2 = points2[mask]
        
        return filtered_matches, filtered_points1, filtered_points2
    
    def match_with_confidence(
        self,
        descriptors1: np.ndarray,
        descriptors2: np.ndarray,
        keypoints1: List[cv2.KeyPoint],
        keypoints2: List[cv2.KeyPoint]
    ) -> Dict[str, Any]:
        """
        Match features and return detailed results with confidence metrics.
        
        Args:
            descriptors1: Descriptors from first image
            descriptors2: Descriptors from second image
            keypoints1: Keypoints from first image
            keypoints2: Keypoints from second image
            
        Returns:
            Dictionary containing:
            - matches: List of DMatch objects
            - points1: Matched points from image1
            - points2: Matched points from image2
            - num_matches: Number of good matches
            - confidence: Match confidence score
        """
        matches, points1, points2 = self.match(
            descriptors1, descriptors2, keypoints1, keypoints2
        )
        
        # Calculate confidence based on number of matches
        # More matches = higher confidence
        num_features = min(len(descriptors1), len(descriptors2))
        if num_features > 0:
            confidence = min(len(matches) / num_features, 1.0)
        else:
            confidence = 0.0
        
        return {
            'matches': matches,
            'points1': points1,
            'points2': points2,
            'num_matches': len(matches),
            'confidence': confidence
        }


def match_features(
    descriptors1: np.ndarray,
    descriptors2: np.ndarray,
    keypoints1: List[cv2.KeyPoint],
    keypoints2: List[cv2.KeyPoint],
    matcher_type: str = "flann",
    ratio_threshold: float = 0.75
) -> Tuple[List[cv2.DMatch], np.ndarray, np.ndarray]:
    """
    Convenience function to match features between two images.
    
    Args:
        descriptors1: Descriptors from first image
        descriptors2: Descriptors from second image
        keypoints1: Keypoints from first image
        keypoints2: Keypoints from second image
        matcher_type: Matching method ('brute_force' or 'flann')
        ratio_threshold: Lowe's ratio test threshold
        
    Returns:
        Tuple of (matches, points1, points2)
    """
    matcher = FeatureMatcher(
        matcher_type=matcher_type,
        ratio_threshold=ratio_threshold
    )
    return matcher.match(descriptors1, descriptors2, keypoints1, keypoints2)

