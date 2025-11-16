"""
Feature extraction module supporting classical and deep learning methods.
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
from enum import Enum
import logging

from ..utils.logger import get_logger

logger = get_logger(__name__)


class FeatureType(Enum):
    """Supported feature extraction methods."""
    SIFT = "sift"
    ORB = "orb"
    SUPERPOINT = "superpoint"  # For future deep learning integration


class FeatureExtractor:
    """
    Unified interface for feature extraction using various methods.
    Supports both classical (SIFT, ORB) and deep learning approaches.
    """
    
    def __init__(
        self,
        feature_type: str = "sift",
        max_features: int = 5000,
        **kwargs
    ):
        """
        Initialize the feature extractor.
        
        Args:
            feature_type: Type of features to extract ('sift', 'orb', 'superpoint')
            max_features: Maximum number of features to extract
            **kwargs: Additional parameters specific to the feature type
        """
        self.feature_type = feature_type.lower()
        self.max_features = max_features
        self.kwargs = kwargs
        
        # Initialize the appropriate detector
        self.detector = self._create_detector()
        
        logger.info(f"Initialized {self.feature_type.upper()} feature extractor")
    
    def _create_detector(self):
        """Create the appropriate feature detector based on feature type."""
        if self.feature_type == FeatureType.SIFT.value:
            return self._create_sift()
        elif self.feature_type == FeatureType.ORB.value:
            return self._create_orb()
        elif self.feature_type == FeatureType.SUPERPOINT.value:
            return self._create_superpoint()
        else:
            raise ValueError(
                f"Unsupported feature type: {self.feature_type}. "
                f"Supported types: sift, orb, superpoint"
            )
    
    def _create_sift(self):
        """Create SIFT detector."""
        # SIFT parameters
        n_features = self.kwargs.get('n_features', self.max_features)
        n_octave_layers = self.kwargs.get('n_octave_layers', 3)
        contrast_threshold = self.kwargs.get('contrast_threshold', 0.04)
        edge_threshold = self.kwargs.get('edge_threshold', 10)
        sigma = self.kwargs.get('sigma', 1.6)
        
        detector = cv2.SIFT_create(
            nfeatures=n_features,
            nOctaveLayers=n_octave_layers,
            contrastThreshold=contrast_threshold,
            edgeThreshold=edge_threshold,
            sigma=sigma
        )
        
        logger.debug(f"Created SIFT detector with {n_features} max features")
        return detector
    
    def _create_orb(self):
        """Create ORB detector."""
        # ORB parameters
        n_features = self.kwargs.get('n_features', self.max_features)
        scale_factor = self.kwargs.get('scale_factor', 1.2)
        n_levels = self.kwargs.get('n_levels', 8)
        edge_threshold = self.kwargs.get('edge_threshold', 31)
        first_level = self.kwargs.get('first_level', 0)
        wta_k = self.kwargs.get('wta_k', 2)
        score_type = self.kwargs.get('score_type', cv2.ORB_HARRIS_SCORE)
        patch_size = self.kwargs.get('patch_size', 31)
        fast_threshold = self.kwargs.get('fast_threshold', 20)
        
        detector = cv2.ORB_create(
            nfeatures=n_features,
            scaleFactor=scale_factor,
            nlevels=n_levels,
            edgeThreshold=edge_threshold,
            firstLevel=first_level,
            WTA_K=wta_k,
            scoreType=score_type,
            patchSize=patch_size,
            fastThreshold=fast_threshold
        )
        
        logger.debug(f"Created ORB detector with {n_features} max features")
        return detector
    
    def _create_superpoint(self):
        """
        Create SuperPoint detector (deep learning-based).
        Note: This is a placeholder for future implementation.
        Requires additional dependencies and model weights.
        """
        logger.warning(
            "SuperPoint is not yet implemented. "
            "Using SIFT as fallback."
        )
        return self._create_sift()
    
    def extract(
        self,
        image: np.ndarray
    ) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """
        Extract features from an image.
        
        Args:
            image: Input image (grayscale or color)
            
        Returns:
            Tuple of (keypoints, descriptors)
            - keypoints: List of cv2.KeyPoint objects
            - descriptors: NumPy array of shape (N, descriptor_size)
            
        Raises:
            ValueError: If image is invalid or no features are found
        """
        # Validate input
        if image is None or image.size == 0:
            raise ValueError("Invalid image provided")
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Ensure proper data type
        if gray.dtype != np.uint8:
            gray = (gray * 255).astype(np.uint8)
        
        # Extract features
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        
        # Validate results
        if keypoints is None or len(keypoints) == 0:
            logger.warning("No features detected in image")
            return [], np.array([])
        
        if descriptors is None:
            logger.warning("No descriptors computed")
            return keypoints, np.array([])
        
        logger.info(
            f"Extracted {len(keypoints)} keypoints with "
            f"{self.feature_type.upper()}"
        )
        
        return keypoints, descriptors
    
    def extract_from_pair(
        self,
        image1: np.ndarray,
        image2: np.ndarray
    ) -> Tuple[
        List[cv2.KeyPoint], np.ndarray,
        List[cv2.KeyPoint], np.ndarray
    ]:
        """
        Extract features from a pair of images.
        
        Args:
            image1: First image
            image2: Second image
            
        Returns:
            Tuple of (keypoints1, descriptors1, keypoints2, descriptors2)
        """
        logger.info("Extracting features from image pair")
        
        kp1, desc1 = self.extract(image1)
        kp2, desc2 = self.extract(image2)
        
        logger.info(
            f"Feature extraction complete: "
            f"{len(kp1)} features in image1, "
            f"{len(kp2)} features in image2"
        )
        
        return kp1, desc1, kp2, desc2
    
    def get_descriptor_type(self) -> type:
        """
        Get the data type of descriptors for this feature type.
        
        Returns:
            Descriptor data type (np.float32 for SIFT, np.uint8 for ORB)
        """
        if self.feature_type == FeatureType.SIFT.value:
            return np.float32
        elif self.feature_type == FeatureType.ORB.value:
            return np.uint8
        else:
            return np.float32
    
    def get_descriptor_size(self) -> int:
        """
        Get the descriptor size for this feature type.
        
        Returns:
            Descriptor dimensionality
        """
        if self.feature_type == FeatureType.SIFT.value:
            return 128
        elif self.feature_type == FeatureType.ORB.value:
            return 32
        else:
            return 128


def extract_features(
    image: np.ndarray,
    feature_type: str = "sift",
    max_features: int = 5000
) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
    """
    Convenience function to extract features from a single image.
    
    Args:
        image: Input image
        feature_type: Type of features ('sift', 'orb', 'superpoint')
        max_features: Maximum number of features to extract
        
    Returns:
        Tuple of (keypoints, descriptors)
    """
    extractor = FeatureExtractor(feature_type=feature_type, max_features=max_features)
    return extractor.extract(image)


def extract_features_from_pair(
    image1: np.ndarray,
    image2: np.ndarray,
    feature_type: str = "sift",
    max_features: int = 5000
) -> Tuple[List[cv2.KeyPoint], np.ndarray, List[cv2.KeyPoint], np.ndarray]:
    """
    Convenience function to extract features from a pair of images.
    
    Args:
        image1: First image
        image2: Second image
        feature_type: Type of features ('sift', 'orb', 'superpoint')
        max_features: Maximum number of features to extract
        
    Returns:
        Tuple of (keypoints1, descriptors1, keypoints2, descriptors2)
    """
    extractor = FeatureExtractor(feature_type=feature_type, max_features=max_features)
    return extractor.extract_from_pair(image1, image2)

