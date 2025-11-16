"""
Unit tests for feature matching module.
"""

import pytest
import numpy as np
import cv2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.feature_extractor import FeatureExtractor
from src.core.feature_matcher import FeatureMatcher, match_features


@pytest.fixture
def sample_features():
    """Create sample features from test images."""
    # Create checkerboard pattern
    size = 480
    square_size = 60
    img = np.zeros((size, size), dtype=np.uint8)
    for i in range(0, size, square_size):
        for j in range(0, size, square_size):
            if ((i // square_size) + (j // square_size)) % 2 == 0:
                img[i:i+square_size, j:j+square_size] = 255
    
    # Create shifted version
    M = np.float32([[1, 0, 30], [0, 1, 20]])
    img2 = cv2.warpAffine(img, M, (size, size))
    
    # Extract features
    extractor = FeatureExtractor(feature_type="sift", max_features=500)
    kp1, desc1 = extractor.extract(img)
    kp2, desc2 = extractor.extract(img2)
    
    return kp1, desc1, kp2, desc2


class TestFeatureMatcher:
    """Test cases for FeatureMatcher class."""
    
    def test_initialization(self):
        """Test FeatureMatcher initialization."""
        matcher = FeatureMatcher(matcher_type="flann")
        assert matcher.matcher_type == "flann"
        assert matcher.ratio_threshold == 0.75
    
    def test_initialization_bf(self):
        """Test BFMatcher initialization."""
        matcher = FeatureMatcher(matcher_type="brute_force")
        assert matcher.matcher_type == "brute_force"
    
    def test_match_sift(self, sample_features):
        """Test matching SIFT features."""
        kp1, desc1, kp2, desc2 = sample_features
        
        matcher = FeatureMatcher(matcher_type="flann")
        matches, points1, points2 = matcher.match(desc1, desc2, kp1, kp2)
        
        assert len(matches) > 0
        assert len(points1) == len(matches)
        assert len(points2) == len(matches)
        assert points1.shape[1] == 2
        assert points2.shape[1] == 2
    
    def test_match_bf(self, sample_features):
        """Test matching with BFMatcher."""
        kp1, desc1, kp2, desc2 = sample_features
        
        matcher = FeatureMatcher(matcher_type="brute_force")
        matches, points1, points2 = matcher.match(desc1, desc2, kp1, kp2)
        
        assert len(matches) > 0
    
    def test_ratio_threshold(self, sample_features):
        """Test different ratio thresholds."""
        kp1, desc1, kp2, desc2 = sample_features
        
        # Lower threshold = fewer matches
        matcher_strict = FeatureMatcher(ratio_threshold=0.6)
        matches_strict, _, _ = matcher_strict.match(desc1, desc2, kp1, kp2)
        
        # Higher threshold = more matches
        matcher_loose = FeatureMatcher(ratio_threshold=0.9)
        matches_loose, _, _ = matcher_loose.match(desc1, desc2, kp1, kp2)
        
        # Loose should have more or equal matches
        assert len(matches_loose) >= len(matches_strict)
    
    def test_match_with_confidence(self, sample_features):
        """Test matching with confidence metrics."""
        kp1, desc1, kp2, desc2 = sample_features
        
        matcher = FeatureMatcher()
        result = matcher.match_with_confidence(desc1, desc2, kp1, kp2)
        
        assert 'matches' in result
        assert 'points1' in result
        assert 'points2' in result
        assert 'num_matches' in result
        assert 'confidence' in result
        assert 0.0 <= result['confidence'] <= 1.0
    
    def test_insufficient_matches(self):
        """Test handling of insufficient matches."""
        # Create features with no overlap
        kp1 = [cv2.KeyPoint(10, 10, 1)]
        desc1 = np.random.rand(1, 128).astype(np.float32)
        kp2 = [cv2.KeyPoint(100, 100, 1)]
        desc2 = np.random.rand(1, 128).astype(np.float32)
        
        matcher = FeatureMatcher()
        matches, points1, points2 = matcher.match(desc1, desc2, kp1, kp2)
        
        # Should return empty results gracefully
        assert isinstance(matches, list)
        assert isinstance(points1, np.ndarray)
        assert isinstance(points2, np.ndarray)
    
    def test_empty_descriptors(self):
        """Test handling of empty descriptors."""
        matcher = FeatureMatcher()
        
        with pytest.raises(ValueError):
            matcher.match(np.array([]), np.array([]), [], [])


class TestConvenienceFunctions:
    """Test convenience functions."""
    
    def test_match_features(self, sample_features):
        """Test match_features convenience function."""
        kp1, desc1, kp2, desc2 = sample_features
        matches, points1, points2 = match_features(desc1, desc2, kp1, kp2)
        assert len(matches) > 0

