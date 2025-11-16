"""
Unit tests for image loading module.
"""

import pytest
import numpy as np
import cv2
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.image_loader import ImageLoader, load_image, load_image_pair


@pytest.fixture
def sample_image():
    """Create a sample test image."""
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_grayscale_image():
    """Create a sample grayscale image."""
    return np.random.randint(0, 255, (480, 640), dtype=np.uint8)


class TestImageLoader:
    """Test cases for ImageLoader class."""
    
    def test_initialization(self):
        """Test ImageLoader initialization."""
        loader = ImageLoader()
        assert loader.target_size is None
        assert loader.grayscale is False
        assert loader.normalize is False
        
        loader = ImageLoader(target_size=(320, 240), grayscale=True, normalize=True)
        assert loader.target_size == (320, 240)
        assert loader.grayscale is True
        assert loader.normalize is True
    
    def test_load_from_array(self, sample_image):
        """Test loading from NumPy array."""
        loader = ImageLoader()
        result = loader.load(sample_image)
        
        assert isinstance(result, np.ndarray)
        assert result.shape == sample_image.shape
        np.testing.assert_array_equal(result, sample_image)
    
    def test_grayscale_conversion(self, sample_image):
        """Test grayscale conversion."""
        loader = ImageLoader(grayscale=True)
        result = loader.load(sample_image)
        
        assert len(result.shape) == 2
        assert result.dtype == np.uint8
    
    def test_normalization(self, sample_image):
        """Test pixel normalization."""
        loader = ImageLoader(normalize=True)
        result = loader.load(sample_image)
        
        assert result.dtype == np.float32
        assert result.min() >= 0.0
        assert result.max() <= 1.0
    
    def test_resize(self, sample_image):
        """Test image resizing."""
        target_size = (320, 240)
        loader = ImageLoader(target_size=target_size)
        result = loader.load(sample_image)
        
        assert result.shape[1] == target_size[0]  # width
        assert result.shape[0] == target_size[1]  # height
    
    def test_load_pair(self, sample_image):
        """Test loading image pairs."""
        loader = ImageLoader()
        img1 = sample_image.copy()
        img2 = sample_image.copy()
        
        result1, result2 = loader.load_pair(img1, img2)
        
        assert result1.shape == result2.shape
        assert isinstance(result1, np.ndarray)
        assert isinstance(result2, np.ndarray)
    
    def test_load_pair_different_sizes(self, sample_image):
        """Test loading image pairs with different sizes (should resize)."""
        loader = ImageLoader()
        img1 = sample_image.copy()
        img2 = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        
        result1, result2 = loader.load_pair(img1, img2)
        
        # Should resize to match first image
        assert result1.shape == result2.shape
    
    def test_invalid_source(self):
        """Test handling of invalid source."""
        loader = ImageLoader()
        
        with pytest.raises(ValueError):
            loader.load("invalid_type")
    
    def test_empty_image(self):
        """Test handling of empty image."""
        loader = ImageLoader()
        empty_img = np.array([])
        
        with pytest.raises(ValueError):
            loader.load(empty_img)


class TestConvenienceFunctions:
    """Test convenience functions."""
    
    def test_load_image(self, sample_image):
        """Test load_image convenience function."""
        result = load_image(sample_image)
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, sample_image)
    
    def test_load_image_grayscale(self, sample_image):
        """Test load_image with grayscale."""
        result = load_image(sample_image, grayscale=True)
        assert len(result.shape) == 2
    
    def test_load_image_pair(self, sample_image):
        """Test load_image_pair convenience function."""
        img1, img2 = load_image_pair(sample_image, sample_image)
        assert img1.shape == img2.shape

