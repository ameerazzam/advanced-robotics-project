"""
Camera calibration module for estimating and managing camera intrinsic parameters.
"""

import numpy as np
from typing import Optional, Dict, Tuple
import logging

from ..utils.logger import get_logger

logger = get_logger(__name__)


class CameraCalibration:
    """
    Manages camera intrinsic parameters and calibration matrix.
    Supports both generic estimation and custom calibration parameters.
    """
    
    def __init__(
        self,
        fx: Optional[float] = None,
        fy: Optional[float] = None,
        cx: Optional[float] = None,
        cy: Optional[float] = None,
        image_width: Optional[int] = None,
        image_height: Optional[int] = None,
        focal_length_factor: float = 1.2
    ):
        """
        Initialize camera calibration.
        
        Args:
            fx: Focal length in x (pixels)
            fy: Focal length in y (pixels)
            cx: Principal point x coordinate (pixels)
            cy: Principal point y coordinate (pixels)
            image_width: Image width (required if fx/fy/cx/cy not provided)
            image_height: Image height (required if fx/fy/cx/cy not provided)
            focal_length_factor: Factor to estimate focal length (default: 1.2)
                               Estimated focal_length = factor * image_width
        """
        self.focal_length_factor = focal_length_factor
        
        if fx is not None and fy is not None and cx is not None and cy is not None:
            # Use provided calibration
            self.fx = fx
            self.fy = fy
            self.cx = cx
            self.cy = cy
            self._is_generic = False
            logger.info("Using custom camera calibration parameters")
        elif image_width is not None and image_height is not None:
            # Estimate generic calibration from image dimensions
            self.fx, self.fy, self.cx, self.cy = self._estimate_calibration(
                image_width, image_height
            )
            self._is_generic = True
            logger.info(
                f"Using generic camera calibration for {image_width}x{image_height} image"
            )
        else:
            # No calibration provided yet
            self.fx = None
            self.fy = None
            self.cx = None
            self.cy = None
            self._is_generic = None
            logger.warning("Camera calibration not initialized")
    
    def _estimate_calibration(
        self,
        width: int,
        height: int
    ) -> Tuple[float, float, float, float]:
        """
        Estimate generic camera calibration from image dimensions.
        
        Args:
            width: Image width in pixels
            height: Image height in pixels
            
        Returns:
            Tuple of (fx, fy, cx, cy)
        """
        # Estimate focal length as a multiple of image width
        fx = self.focal_length_factor * width
        fy = self.focal_length_factor * width  # Typically square pixels
        
        # Principal point at image center
        cx = width / 2.0
        cy = height / 2.0
        
        logger.debug(
            f"Estimated calibration: fx={fx:.2f}, fy={fy:.2f}, "
            f"cx={cx:.2f}, cy={cy:.2f}"
        )
        
        return fx, fy, cx, cy
    
    def update_from_image_size(self, width: int, height: int):
        """
        Update calibration based on image dimensions if using generic calibration.
        
        Args:
            width: Image width
            height: Image height
        """
        if self._is_generic or self.fx is None:
            self.fx, self.fy, self.cx, self.cy = self._estimate_calibration(
                width, height
            )
            self._is_generic = True
            logger.debug(f"Updated calibration for {width}x{height} image")
    
    def get_intrinsic_matrix(self) -> np.ndarray:
        """
        Get the camera intrinsic matrix (K matrix).
        
        Returns:
            3x3 camera intrinsic matrix:
            [[fx,  0, cx],
             [ 0, fy, cy],
             [ 0,  0,  1]]
             
        Raises:
            ValueError: If calibration is not initialized
        """
        if self.fx is None:
            raise ValueError(
                "Camera calibration not initialized. "
                "Provide calibration parameters or image dimensions."
            )
        
        K = np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=np.float64)
        
        return K
    
    def get_parameters(self) -> Dict[str, float]:
        """
        Get calibration parameters as a dictionary.
        
        Returns:
            Dictionary with keys: fx, fy, cx, cy
        """
        return {
            'fx': self.fx,
            'fy': self.fy,
            'cx': self.cx,
            'cy': self.cy
        }
    
    def is_generic(self) -> bool:
        """
        Check if using generic (estimated) calibration.
        
        Returns:
            True if using estimated calibration, False if custom
        """
        return self._is_generic if self._is_generic is not None else True
    
    def set_parameters(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float
    ):
        """
        Set custom calibration parameters.
        
        Args:
            fx: Focal length in x
            fy: Focal length in y
            cx: Principal point x
            cy: Principal point y
        """
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self._is_generic = False
        logger.info("Updated to custom calibration parameters")
    


    def __repr__(self) -> str:
        """String representation of calibration."""
        if self.fx is None:
            return "CameraCalibration(Not initialized)"
        
        calib_type = "Generic" if self.is_generic() else "Custom"
        return (
            f"CameraCalibration({calib_type}): "
            f"fx={self.fx:.2f}, fy={self.fy:.2f}, "
            f"cx={self.cx:.2f}, cy={self.cy:.2f}"
        )


def create_calibration(
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
    camera_params: Optional[Dict[str, float]] = None,
    focal_length_factor: float = 1.2
) -> CameraCalibration:
    """
    Create a camera calibration object.
    
    Args:
        image_width: Image width (for generic calibration)
        image_height: Image height (for generic calibration)
        camera_params: Custom calibration parameters dict with keys:
                      fx, fy, cx, cy
        focal_length_factor: Factor for generic focal length estimation
        
    Returns:
        CameraCalibration object
        
    Examples:
        # Generic calibration
        calib = create_calibration(image_width=640, image_height=480)
        
        # Custom calibration
        calib = create_calibration(
            camera_params={'fx': 718.856, 'fy': 718.856, 
                          'cx': 607.1928, 'cy': 185.2157}
        )
    """
    if camera_params is not None:
        # Use custom parameters
        return CameraCalibration(
            fx=camera_params.get('fx'),
            fy=camera_params.get('fy'),
            cx=camera_params.get('cx'),
            cy=camera_params.get('cy')
        )
    elif image_width is not None and image_height is not None:
        # Use generic estimation
        return CameraCalibration(
            image_width=image_width,
            image_height=image_height,
            focal_length_factor=focal_length_factor
        )
    else:
        # Create empty calibration (will need to be updated later)
        return CameraCalibration()


def estimate_intrinsic_matrix(
    image_width: int,
    image_height: int,
    focal_length_factor: float = 1.2
) -> np.ndarray:
    """
    Convenience function to estimate intrinsic matrix from image dimensions.
    
    Args:
        image_width: Image width in pixels
        image_height: Image height in pixels
        focal_length_factor: Factor to estimate focal length
        
    Returns:
        3x3 camera intrinsic matrix
    """
    calib = CameraCalibration(
        image_width=image_width,
        image_height=image_height,
        focal_length_factor=focal_length_factor
    )
    return calib.get_intrinsic_matrix()

