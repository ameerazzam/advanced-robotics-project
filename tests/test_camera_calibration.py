"""
Unit tests for camera calibration module.
"""

import pytest
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.camera_calibration import CameraCalibration, create_calibration, estimate_intrinsic_matrix


class TestCameraCalibration:
    """Test cases for CameraCalibration class."""
    
    def test_initialization_with_params(self):
        """Test initialization with custom parameters."""
        calib = CameraCalibration(
            fx=718.856,
            fy=718.856,
            cx=607.1928,
            cy=185.2157
        )
        
        assert calib.fx == 718.856
        assert calib.fy == 718.856
        assert calib.cx == 607.1928
        assert calib.cy == 185.2157
        assert not calib.is_generic()
    
    def test_initialization_with_image_size(self):
        """Test initialization with image dimensions (generic calibration)."""
        calib = CameraCalibration(
            image_width=640,
            image_height=480
        )
        
        assert calib.fx is not None
        assert calib.fy is not None
        assert calib.cx == 320.0  # width / 2
        assert calib.cy == 240.0  # height / 2
        assert calib.is_generic()
    
    def test_initialization_empty(self):
        """Test initialization without parameters."""
        calib = CameraCalibration()
        
        assert calib.fx is None
        assert calib.fy is None
        assert calib.cx is None
        assert calib.cy is None
    
    def test_get_intrinsic_matrix(self):
        """Test getting intrinsic matrix."""
        calib = CameraCalibration(
            fx=718.856,
            fy=718.856,
            cx=607.1928,
            cy=185.2157
        )
        
        K = calib.get_intrinsic_matrix()
        
        assert K.shape == (3, 3)
        assert K[0, 0] == 718.856  # fx
        assert K[1, 1] == 718.856  # fy
        assert K[0, 2] == 607.1928  # cx
        assert K[1, 2] == 185.2157  # cy
        assert K[2, 2] == 1.0
        assert K[0, 1] == 0.0  # no skew
    
    def test_get_intrinsic_matrix_uninitialized(self):
        """Test getting intrinsic matrix when not initialized."""
        calib = CameraCalibration()
        
        with pytest.raises(ValueError):
            calib.get_intrinsic_matrix()
    
    def test_update_from_image_size(self):
        """Test updating calibration from image size."""
        calib = CameraCalibration(image_width=640, image_height=480)
        
        original_fx = calib.fx
        
        # Update with new size
        calib.update_from_image_size(1280, 720)
        
        assert calib.fx != original_fx
        assert calib.cx == 640.0  # 1280 / 2
        assert calib.cy == 360.0  # 720 / 2
    
    def test_get_parameters(self):
        """Test getting parameters as dictionary."""
        calib = CameraCalibration(
            fx=718.856,
            fy=718.856,
            cx=607.1928,
            cy=185.2157
        )
        
        params = calib.get_parameters()
        
        assert params['fx'] == 718.856
        assert params['fy'] == 718.856
        assert params['cx'] == 607.1928
        assert params['cy'] == 185.2157
    
    def test_set_parameters(self):
        """Test setting custom parameters."""
        calib = CameraCalibration()
        
        calib.set_parameters(
            fx=800.0,
            fy=800.0,
            cx=320.0,
            cy=240.0
        )
        
        assert calib.fx == 800.0
        assert calib.fy == 800.0
        assert calib.cx == 320.0
        assert calib.cy == 240.0
        assert not calib.is_generic()
    
    def test_focal_length_factor(self):
        """Test focal length estimation with custom factor."""
        factor = 1.5
        calib = CameraCalibration(
            image_width=640,
            image_height=480,
            focal_length_factor=factor
        )
        
        expected_fx = factor * 640
        assert calib.fx == expected_fx


class TestCreateCalibration:
    """Test create_calibration factory function."""
    
    def test_create_with_params(self):
        """Test creating calibration with custom params."""
        camera_params = {
            'fx': 718.856,
            'fy': 718.856,
            'cx': 607.1928,
            'cy': 185.2157
        }
        
        calib = create_calibration(camera_params=camera_params)
        
        assert calib.fx == 718.856
        assert not calib.is_generic()
    
    def test_create_with_image_size(self):
        """Test creating calibration with image size."""
        calib = create_calibration(image_width=640, image_height=480)
        
        assert calib.fx is not None
        assert calib.is_generic()
    
    def test_create_empty(self):
        """Test creating empty calibration."""
        calib = create_calibration()
        
        assert calib.fx is None


class TestEstimateIntrinsicMatrix:
    """Test estimate_intrinsic_matrix function."""
    
    def test_estimate_intrinsic_matrix(self):
        """Test estimating intrinsic matrix from dimensions."""
        K = estimate_intrinsic_matrix(640, 480)
        
        assert K.shape == (3, 3)
        assert K[0, 0] > 0  # fx
        assert K[1, 1] > 0  # fy
        assert K[0, 2] == 320.0  # cx
        assert K[1, 2] == 240.0  # cy
        assert K[2, 2] == 1.0

