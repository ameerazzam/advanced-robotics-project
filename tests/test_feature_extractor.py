"""
Unit tests for feature extraction module.
"""

import pytest
import numpy as np
import cv2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.feature_extractor import FeatureExtractor, extract_features


@pytest.fixture
def sample_image():
    """Create a sample test image with features."""
    # Create checkerboard pattern for better feature detection
    size = 480
    square_size = 60
    img = np.zeros((size, size), dtype=np.uint8)
    for i in range(0, size, square_size):
        for j in range(0, size, square_size):
            if ((i // square_size) + (j // square_size)) % 2 == 0:
                img[i:i+square_size, j:j+square_size] = 255
    return img


class TestFeatureExtractor:
    """Test cases for FeatureExtractor class."""
    
    def test_initialization_sift(self):
        """Test SIFT extractor initialization."""
        extractor = FeatureExtractor(feature_type="sift")
        assert extractor.feature_type == "sift"
        assert extractor.max_features == 5000
        assert extractor.detector is not None
    
    def test_initialization_orb(self):
        """Test ORB extractor initialization."""
        extractor = FeatureExtractor(feature_type="orb")
        assert extractor.feature_type == "orb"
        assert extractor.detector is not None
    
    def test_invalid_feature_type(self):
        """Test handling of invalid feature type."""
        with pytest.raises(ValueError):
            FeatureExtractor(feature_type="invalid")
    
    def test_extract_sift(self, sample_image):
        """Test SIFT feature extraction."""
        extractor = FeatureExtractor(feature_type="sift", max_features=1000)
        keypoints, descriptors = extractor.extract(sample_image)
        
        assert len(keypoints) > 0
        assert descriptors is not None
        assert len(keypoints) == len(descriptors)
        assert descriptors.dtype == np.float32
    
    def test_extract_orb(self, sample_image):
        """Test ORB feature extraction."""
        extractor = FeatureExtractor(feature_type="orb", max_features=1000)
        keypoints, descriptors = extractor.extract(sample_image)
        
        assert len(keypoints) > 0
        assert descriptors is not None
        assert len(keypoints) == len(descriptors)
        assert descriptors.dtype == np.uint8
    
    def test_extract_from_color_image(self, sample_image):
        """Test extraction from color image (should convert to grayscale)."""
        color_img = cv2.cvtColor(sample_image, cv2.COLOR_GRAY2RGB)
        extractor = FeatureExtractor(feature_type="sift")
        keypoints, descriptors = extractor.extract(color_img)
        
        assert len(keypoints) > 0
        assert descriptors is not None
    
    def test_extract_from_pair(self, sample_image):
        """Test feature extraction from image pair."""
        extractor = FeatureExtractor(feature_type="sift")
        img2 = np.roll(sample_image, 50, axis=1)  # Shift image
        
        kp1, desc1, kp2, desc2 = extractor.extract_from_pair(sample_image, img2)
        
        assert len(kp1) > 0
        assert len(kp2) > 0
        assert desc1 is not None
        assert desc2 is not None
    
    def test_get_descriptor_type_sift(self):
        """Test descriptor type for SIFT."""
        extractor = FeatureExtractor(feature_type="sift")
        assert extractor.get_descriptor_type() == np.float32
    
    def test_get_descriptor_type_orb(self):
        """Test descriptor type for ORB."""
        extractor = FeatureExtractor(feature_type="orb")
        assert extractor.get_descriptor_type() == np.uint8
    
    def test_get_descriptor_size_sift(self):
        """Test descriptor size for SIFT."""
        extractor = FeatureExtractor(feature_type="sift")
        assert extractor.get_descriptor_size() == 128
    
    def test_get_descriptor_size_orb(self):
        """Test descriptor size for ORB."""
        extractor = FeatureExtractor(feature_type="orb")
        assert extractor.get_descriptor_size() == 32
    
    def test_empty_image(self):
        """Test handling of empty image."""
        extractor = FeatureExtractor(feature_type="sift")
        empty_img = np.array([])
        
        with pytest.raises(ValueError):
            extractor.extract(empty_img)
    
    def test_normalized_image(self, sample_image):
        """Test extraction from normalized image."""
        normalized = sample_image.astype(np.float32) / 255.0
        extractor = FeatureExtractor(feature_type="sift")
        keypoints, descriptors = extractor.extract(normalized)
        
        assert len(keypoints) > 0


class TestConvenienceFunctions:
    """Test convenience functions."""
    
    def test_extract_features(self, sample_image):
        """Test extract_features convenience function."""
        keypoints, descriptors = extract_features(sample_image, feature_type="sift")
        assert len(keypoints) > 0
        assert descriptors is not None

