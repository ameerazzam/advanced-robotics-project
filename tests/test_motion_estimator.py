"""
Unit tests for motion estimation module.
"""

import pytest
import numpy as np
import cv2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.motion_estimator import MotionEstimator, estimate_motion, compute_transformation_matrix
from src.core.camera_calibration import CameraCalibration


@pytest.fixture
def sample_correspondences():
    """Create sample point correspondences with known transformation."""
    # Generate 3D points
    points_3d = np.random.rand(50, 3) * 10 - 5
    
    # Create camera matrix
    K = np.array([
        [718.856, 0, 607.1928],
        [0, 718.856, 185.2157],
        [0, 0, 1]
    ])
    
    # Create a known transformation (small rotation and translation)
    angle = 0.1  # radians
    R_true = np.array([
        [np.cos(angle), -np.sin(angle), 0],
        [np.sin(angle), np.cos(angle), 0],
        [0, 0, 1]
    ])
    t_true = np.array([[0.5], [0.3], [0.1]])
    
    # Project points to first camera (identity pose)
    points1_3d = points_3d
    points1_2d = cv2.projectPoints(
        points1_3d, np.zeros(3), np.zeros(3), K, None
    )[0].reshape(-1, 2)
    
    # Project points to second camera (transformed pose)
    points2_3d = (R_true @ points1_3d.T + t_true).T
    points2_2d = cv2.projectPoints(
        points2_3d, np.zeros(3), np.zeros(3), K, None
    )[0].reshape(-1, 2)
    
    return points1_2d, points2_2d, K, R_true, t_true


class TestMotionEstimator:
    """Test cases for MotionEstimator class."""
    
    def test_initialization(self):
        """Test MotionEstimator initialization."""
        estimator = MotionEstimator()
        assert estimator.calibration is None
        assert estimator.ransac_threshold == 1.0
    
    def test_initialization_with_calibration(self):
        """Test initialization with calibration."""
        calib = CameraCalibration(image_width=640, image_height=480)
        estimator = MotionEstimator(calibration=calib)
        
        assert estimator.calibration == calib
    
    def test_estimate(self, sample_correspondences):
        """Test motion estimation."""
        points1, points2, K, _, _ = sample_correspondences
        
        estimator = MotionEstimator()
        result = estimator.estimate(points1, points2, K)
        
        assert result['success']
        assert 'translation' in result
        assert 'rotation' in result
        assert 'rotation_matrix' in result
        assert result['translation'].shape == (3,)
        assert result['rotation'].shape == (3,)
        assert result['rotation_matrix'].shape == (3, 3)
    
    def test_estimate_insufficient_points(self):
        """Test handling of insufficient points."""
        points1 = np.random.rand(5, 2)
        points2 = np.random.rand(5, 2)
        K = np.eye(3)
        
        estimator = MotionEstimator()
        
        with pytest.raises(ValueError):
            estimator.estimate(points1, points2, K)
    
    def test_estimate_with_calibration(self, sample_correspondences):
        """Test estimation using stored calibration."""
        points1, points2, K, _, _ = sample_correspondences
        
        calib = CameraCalibration(
            fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2]
        )
        estimator = MotionEstimator(calibration=calib)
        
        # Should use calibration from estimator
        result = estimator.estimate(points1, points2)
        
        assert result['success']
    
    def test_estimate_no_calibration(self):
        """Test estimation without calibration raises error."""
        points1 = np.random.rand(10, 2)
        points2 = np.random.rand(10, 2)
        
        estimator = MotionEstimator()
        
        with pytest.raises(ValueError):
            estimator.estimate(points1, points2)
    
    def test_rotation_matrix_to_euler(self):
        """Test rotation matrix to Euler angles conversion."""
        estimator = MotionEstimator()
        
        # Identity rotation
        R = np.eye(3)
        roll, pitch, yaw = estimator._rotation_matrix_to_euler_angles(R)
        
        assert abs(roll) < 1e-6
        assert abs(pitch) < 1e-6
        assert abs(yaw) < 1e-6
    
    def test_euler_to_rotation_matrix(self):
        """Test Euler angles to rotation matrix conversion."""
        estimator = MotionEstimator()
        
        roll, pitch, yaw = 0.1, 0.2, 0.3
        R = estimator._euler_angles_to_rotation_matrix(roll, pitch, yaw)
        
        assert R.shape == (3, 3)
        # Check orthogonality
        np.testing.assert_array_almost_equal(
            R @ R.T, np.eye(3), decimal=5
        )
        # Check determinant = 1
        assert abs(np.linalg.det(R) - 1.0) < 1e-6
    
    def test_estimate_with_uncertainty(self, sample_correspondences):
        """Test estimation with uncertainty metrics."""
        points1, points2, K, _, _ = sample_correspondences
        
        estimator = MotionEstimator()
        result = estimator.estimate_with_uncertainty(points1, points2, K)
        
        assert 'confidence' in result
        assert 'inlier_ratio' in result
        assert 0.0 <= result['confidence'] <= 1.0


class TestComputeTransformationMatrix:
    """Test transformation matrix computation."""
    
    def test_compute_transformation_matrix(self):
        """Test creating 4x4 transformation matrix."""
        R = np.eye(3)
        t = np.array([1, 2, 3])
        
        T = compute_transformation_matrix(R, t)
        
        assert T.shape == (4, 4)
        np.testing.assert_array_equal(T[:3, :3], R)
        np.testing.assert_array_equal(T[:3, 3], t)
        assert T[3, 3] == 1.0


class TestConvenienceFunctions:
    """Test convenience functions."""
    
    def test_estimate_motion(self, sample_correspondences):
        """Test estimate_motion convenience function."""
        points1, points2, K, _, _ = sample_correspondences
        
        result = estimate_motion(points1, points2, K)
        
        assert result['success']
        assert 'translation' in result
        assert 'rotation' in result

