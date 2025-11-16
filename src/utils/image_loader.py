"""
Image loading and preprocessing utilities for the 6 DoF motion estimation system.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Union, Tuple, Optional
from PIL import Image
import logging

from .logger import get_logger

logger = get_logger(__name__)


class ImageLoader:
    """
    Handles loading and preprocessing of images from various sources.
    Designed to be compatible with both static images and video frames.
    """
    
    def __init__(
        self,
        target_size: Optional[Tuple[int, int]] = None,
        grayscale: bool = False,
        normalize: bool = False
    ):
        """
        Initialize the image loader.
        
        Args:
            target_size: Optional (width, height) to resize images to
            grayscale: Convert images to grayscale
            normalize: Normalize pixel values to [0, 1]
        """
        self.target_size = target_size
        self.grayscale = grayscale
        self.normalize = normalize
        
    def load(
        self,
        source: Union[str, Path, np.ndarray, Image.Image]
    ) -> np.ndarray:
        """
        Load an image from various sources.
        
        Args:
            source: Image source - can be:
                - File path (str or Path)
                - NumPy array (from video frame)
                - PIL Image
                
        Returns:
            Loaded and preprocessed image as NumPy array
            
        Raises:
            ValueError: If source type is unsupported or image cannot be loaded
            FileNotFoundError: If file path does not exist
        """
        # Load image based on source type
        if isinstance(source, (str, Path)):
            image = self._load_from_file(source)
        elif isinstance(source, np.ndarray):
            image = source.copy()
        elif isinstance(source, Image.Image):
            image = self._load_from_pil(source)
        else:
            raise ValueError(f"Unsupported source type: {type(source)}")
        
        # Validate image
        if image is None or image.size == 0:
            raise ValueError("Failed to load image or image is empty")
        
        # Preprocess
        image = self._preprocess(image)
        
        logger.debug(f"Loaded image with shape: {image.shape}")
        return image
    
    def _load_from_file(self, file_path: Union[str, Path]) -> np.ndarray:
        """Load image from file path using OpenCV."""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Image file not found: {file_path}")
        
        # Load with OpenCV (returns BGR by default)
        image = cv2.imread(str(file_path))
        
        if image is None:
            raise ValueError(f"Failed to load image from: {file_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        logger.info(f"Loaded image from file: {file_path}")
        return image
    
    def _load_from_pil(self, pil_image: Image.Image) -> np.ndarray:
        """Convert PIL Image to NumPy array."""
        image = np.array(pil_image)
        
        # Ensure RGB format
        if len(image.shape) == 2:
            # Grayscale - convert to RGB
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            # RGBA - convert to RGB
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        
        return image
    
    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """Apply preprocessing steps to the image."""
        # Resize if target size is specified
        if self.target_size is not None:
            image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)
            logger.debug(f"Resized image to: {self.target_size}")
        
        # Convert to grayscale if requested
        if self.grayscale:
            if len(image.shape) == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                logger.debug("Converted image to grayscale")
        
        # Normalize if requested
        if self.normalize:
            image = image.astype(np.float32) / 255.0
            logger.debug("Normalized image to [0, 1]")
        
        return image
    
    def load_pair(
        self,
        source1: Union[str, Path, np.ndarray, Image.Image],
        source2: Union[str, Path, np.ndarray, Image.Image]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load a pair of images with consistent preprocessing.
        
        Args:
            source1: First image source
            source2: Second image source
            
        Returns:
            Tuple of (image1, image2) as NumPy arrays
        """
        logger.info("Loading image pair")
        image1 = self.load(source1)
        image2 = self.load(source2)
        
        # Ensure images have the same shape
        if image1.shape != image2.shape:
            logger.warning(
                f"Image shapes differ: {image1.shape} vs {image2.shape}. "
                f"Resizing to match first image."
            )
            if len(image1.shape) == 2:
                h, w = image1.shape
            else:
                h, w = image1.shape[:2]
            image2 = cv2.resize(image2, (w, h), interpolation=cv2.INTER_LINEAR)
        
        return image1, image2


def load_image(
    source: Union[str, Path, np.ndarray, Image.Image],
    grayscale: bool = False,
    target_size: Optional[Tuple[int, int]] = None
) -> np.ndarray:
    """
    Convenience function to load a single image.
    
    Args:
        source: Image source (file path, array, or PIL Image)
        grayscale: Convert to grayscale
        target_size: Optional (width, height) to resize to
        
    Returns:
        Loaded image as NumPy array
    """
    loader = ImageLoader(target_size=target_size, grayscale=grayscale)
    return loader.load(source)


def load_image_pair(
    source1: Union[str, Path, np.ndarray, Image.Image],
    source2: Union[str, Path, np.ndarray, Image.Image],
    grayscale: bool = False,
    target_size: Optional[Tuple[int, int]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience function to load a pair of images.
    
    Args:
        source1: First image source
        source2: Second image source
        grayscale: Convert to grayscale
        target_size: Optional (width, height) to resize to
        
    Returns:
        Tuple of (image1, image2) as NumPy arrays
    """
    loader = ImageLoader(target_size=target_size, grayscale=grayscale)
    return loader.load_pair(source1, source2)

