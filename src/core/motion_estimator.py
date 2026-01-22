"""
Motion estimation module for computing 6 DoF camera transformation.
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Any, Optional
import logging

from ..utils.logger import get_logger
from .camera_calibration import CameraCalibration

logger = get_logger(__name__)


class MotionEstimator:
    """
    Estimates 6 degrees of freedom (6 DoF) camera motion between two images.
    Computes translation (X, Y, Z) and rotation (roll, pitch, yaw).
    
    Coordinate System:
    Uses standard robotics convention (X-forward, Y-left, Z-up).
    Internally converts from OpenCV's coordinate system (X-right, Y-down, Z-forward)
    to standard robotics convention for the output.
    """
    
    def __init__(
        self,
        calibration: Optional[CameraCalibration] = None,
        ransac_threshold: float = 1.0,
        ransac_confidence: float = 0.999
    ):
        """
        Initialize the motion estimator.
        
        Args:
            calibration: Camera calibration object
            ransac_threshold: RANSAC threshold for Essential matrix estimation
            ransac_confidence: RANSAC confidence level
        """
        self.calibration = calibration
        self.ransac_threshold = ransac_threshold
        self.ransac_confidence = ransac_confidence
        
        logger.info("Initialized motion estimator")
    
    def _opencv_to_robotics_transform(self) -> np.ndarray:
        """
        Get the coordinate transformation matrix from OpenCV to standard robotics convention.
        
        OpenCV convention: X-right, Y-down, Z-forward
        Standard robotics convention: X-forward, Y-left, Z-up
        
        Returns:
            3x3 transformation matrix
        """
        # Transformation matrix: OpenCV -> Standard Robotics
        # [Standard X]   [0  0  1] [OpenCV X]
        # [Standard Y] = [-1 0  0] [OpenCV Y]
        # [Standard Z]   [0 -1  0] [OpenCV Z]
        return np.array([
            [0, 0, 1],   # OpenCV Z -> Standard X (forward)
            [-1, 0, 0],  # OpenCV X -> Standard Y (left, negated)
            [0, -1, 0]   # OpenCV Y -> Standard Z (up, negated)
        ], dtype=np.float64)
    
    def estimate(
        self,
        points1: np.ndarray,
        points2: np.ndarray,
        K: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Estimate 6 DoF motion from matched points.
        
        Returns poses in standard robotics coordinate convention:
        - X: forward
        - Y: left
        - Z: up
        
        Args:
            points1: Matched points from first image (Nx2)
            points2: Matched points from second image (Nx2)
            K: Camera intrinsic matrix (3x3). If None, uses self.calibration
            
        Returns:
            Dictionary containing:
            - translation: 3D translation vector [X, Y, Z] in standard robotics convention
            - rotation: Euler angles [roll, pitch, yaw] in radians
            - rotation_matrix: 3x3 rotation matrix in standard robotics convention
            - num_inliers: Number of inliers after RANSAC
            - success: Whether estimation succeeded
            - scale_ambiguous: Note about scale ambiguity in monocular vision
            
        Raises:
            ValueError: If insufficient points or invalid inputs
        """
        # Validate inputs
        if len(points1) < 8 or len(points2) < 8:
            raise ValueError(
                f"Not enough point correspondences ({len(points1)} < 8). "
                f"Need at least 8 points for Essential matrix estimation."
            )
        
        # Get camera intrinsic matrix
        if K is None:
            if self.calibration is None:
                raise ValueError(
                    "No camera calibration provided. "
                    "Provide K matrix or set calibration."
                )
            K = self.calibration.get_intrinsic_matrix()
        
        logger.info(
            f"Estimating motion from {len(points1)} point correspondences"
        )
        
        # Check if points are identical or have insufficient motion
        # If point correspondences barely moved, Essential matrix estimation is unreliable
        point_differences = np.linalg.norm(points1 - points2, axis=1)
        max_point_diff = np.max(point_differences)
        mean_point_diff = np.mean(point_differences)
        median_point_diff = np.median(point_differences)
        
        # If all points are within 0.1 pixels, treat as identical images
        if max_point_diff < 0.1:
            logger.info(
                f"Detected identical images (max point difference: {max_point_diff:.6f} pixels). "
                f"Returning identity pose."
            )
            return {
                'translation': np.zeros(3),
                'rotation': np.zeros(3),
                'rotation_matrix': np.eye(3),
                'rotation_matrix_opencv': np.eye(3),
                'translation_opencv': np.zeros(3),
                'essential_matrix': None,
                'num_inliers': len(points1),
                'num_pose_inliers': len(points1),
                'success': True,
                'scale_ambiguous': True,
                'is_pure_rotation': False,
                'K': K
            }
        
        # Log motion statistics for debugging
        logger.debug(
            f"Point motion: median={median_point_diff:.2f}px, "
            f"mean={mean_point_diff:.2f}px, max={max_point_diff:.2f}px"
        )
        
        # MINIMUM MOTION CHECK: If median point displacement is too small,
        # Essential matrix estimation becomes numerically unstable.
        # This commonly happens with high-fps video where consecutive frames are very similar.
        # NOTE: Lower values = more frames accepted (but may be noisier)
        # Try: 2.0 (strict), 1.0 (medium), 0.5 (permissive)
        MIN_MEDIAN_MOTION_PIXELS = 1.0  # Relaxed from 2.0 to accept more frames
        if median_point_diff < MIN_MEDIAN_MOTION_PIXELS:
            logger.warning(
                f"Insufficient motion between frames: median displacement = {median_point_diff:.2f} pixels "
                f"(need at least {MIN_MEDIAN_MOTION_PIXELS}). Skipping this frame pair."
            )
            result = self._create_failed_result()
            result['num_inliers'] = len(points1)
            result['skip_reason'] = 'insufficient_motion'
            return result
        
        # Compute Essential Matrix with RANSAC
        num_input_points = len(points1)
        logger.info(
            f"Computing Essential matrix from {num_input_points} matched points "
            f"(need at least 8 inliers after RANSAC)"
        )
        
        E, mask = cv2.findEssentialMat(
            points1,
            points2,
            K,
            method=cv2.RANSAC,
            prob=self.ransac_confidence,
            threshold=self.ransac_threshold
        )
        
        if E is None:
            logger.error("Failed to compute Essential matrix")
            return self._create_failed_result()
        
        # Count inliers
        num_inliers = int(np.sum(mask))
        inlier_ratio = num_inliers / num_input_points * 100 if num_input_points > 0 else 0
        logger.info(
            f"Essential matrix computed with {num_inliers} inliers "
            f"({inlier_ratio:.1f}% of {num_input_points} input points)"
        )
        
        if num_inliers < 8:
            logger.error(
                f"Too few inliers: {num_inliers} < 8 (required for Essential matrix).\n"
                f"  Input matches: {num_input_points}\n"
                f"  Inlier ratio: {inlier_ratio:.1f}%\n"
                f"  RANSAC threshold: {self.ransac_threshold}\n"
                f"  Suggestions:\n"
                f"    - Images may be too different (not enough overlap)\n"
                f"    - Try increasing max_features (currently may be too low)\n"
                f"    - Try relaxing RANSAC threshold (currently {self.ransac_threshold})\n"
                f"    - Check image quality and ensure sufficient texture/features"
            )
            return self._create_failed_result()
        
        # Recover pose (R and t) from Essential matrix
        # Note: cv2.recoverPose returns pose in OpenCV coordinate system
        num_points, R_opencv, t_opencv, pose_mask = cv2.recoverPose(
            E, points1, points2, K, mask=mask
        )
        
        logger.info(
            f"Recovered pose with {num_points} points passing cheirality check"
        )
        
        # QUALITY CHECK: Require minimum pose inliers for reliable estimation
        # If too few points pass cheirality check, the pose is unreliable
        # Use adaptive threshold: at least X% of inliers, minimum Y points
        # NOTE: Lower values = more poses accepted (but may have drift)
        # Try: RATIO 0.10 (strict), 0.05 (medium) | ABSOLUTE 20 (strict), 10 (medium), 8 (permissive)
        MIN_POSE_INLIERS_RATIO = 0.02  # Very permissive
        MIN_POSE_INLIERS_ABSOLUTE = 4   # Very permissive - accept weak poses
        
        min_required = max(MIN_POSE_INLIERS_ABSOLUTE, int(num_inliers * MIN_POSE_INLIERS_RATIO))
        
        # Track if this is a pure rotation (low cheirality) scenario
        is_pure_rotation = False
        
        if num_points < min_required:
            # PURE ROTATION FALLBACK:
            # Low cheirality often happens during pure rotation (panning), where
            # triangulation is ill-defined. Instead of rejecting these frames entirely
            # (which causes trajectory to freeze and then snap/explode), we accept
            # the rotation matrix as valid but force translation to zero.
            logger.warning(
                f"Low cheirality detected: only {num_points} points passed check "
                f"(need at least {min_required}). Assuming PURE ROTATION - "
                f"translation will be set to zero, rotation matrix preserved."
            )
            is_pure_rotation = True
            # Force translation to zero - rotation is still valid
            t_opencv = np.zeros((3, 1), dtype=np.float64)
        
        # Store OpenCV convention pose (before transformation)
        R_opencv_3x3 = R_opencv.copy()
        t_opencv_3x1 = t_opencv.copy()
        
        # Transform from OpenCV coordinate system to standard robotics convention
        R_transform = self._opencv_to_robotics_transform()
        
        # Transform rotation matrix: R_robotics = R_transform @ R_opencv @ R_transform.T
        R = R_transform @ R_opencv @ R_transform.T
        
        # Transform translation vector: t_robotics = R_transform @ t_opencv
        t = R_transform @ t_opencv
        
        # Check for near-zero motion (handles identical images case)
        # If rotation is very close to identity and translation is very small, treat as no motion
        rotation_angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
        translation_magnitude = np.linalg.norm(t)
        
        # Thresholds: 0.1 degrees rotation and 0.001 relative translation
        rotation_threshold = np.deg2rad(0.1)  # ~0.1 degrees
        translation_threshold = 0.001
        
        if rotation_angle < rotation_threshold and translation_magnitude < translation_threshold:
            logger.info(
                f"Detected near-zero motion (rotation: {np.rad2deg(rotation_angle):.4f}°, "
                f"translation: {translation_magnitude:.6f}). Returning identity pose."
            )
            R = np.eye(3)
            t = np.zeros((3, 1))
            # Also set OpenCV pose to identity for consistency
            R_opencv_3x3 = np.eye(3)
            t_opencv_3x1 = np.zeros((3, 1))
        
        # Convert rotation matrix to Euler angles
        roll, pitch, yaw = self._rotation_matrix_to_euler_angles(R)
        
        # Create result
        result = {
            'translation': t.flatten(),  # 3D vector (robotics convention)
            'rotation': np.array([roll, pitch, yaw]),  # Euler angles in radians
            'rotation_matrix': R,  # 3x3 matrix (robotics convention)
            'rotation_matrix_opencv': R_opencv_3x3,  # 3x3 matrix (OpenCV convention)
            'translation_opencv': t_opencv_3x1.flatten(),  # 3D vector (OpenCV convention)
            'essential_matrix': E,  # 3x3 matrix
            'num_inliers': num_inliers,
            'num_pose_inliers': num_points,
            'success': True,
            'scale_ambiguous': True,  # Monocular vision has scale ambiguity
            'is_pure_rotation': is_pure_rotation,  # True if cheirality check failed (rotation-only fallback)
            'K': K
        }
        
        rotation_mode = " (PURE ROTATION - translation zeroed)" if is_pure_rotation else ""
        logger.info(
            f"Motion estimation successful{rotation_mode}:\n"
            f"  Translation: [{t[0, 0]:.4f}, {t[1, 0]:.4f}, {t[2, 0]:.4f}]\n"
            f"  Rotation (deg): [roll={np.rad2deg(roll):.2f}, "
            f"pitch={np.rad2deg(pitch):.2f}, yaw={np.rad2deg(yaw):.2f}]"
        )
        
        return result
    
    def _rotation_matrix_to_euler_angles(self, R: np.ndarray) -> Tuple[float, float, float]:
        """
        Convert rotation matrix to Euler angles (roll, pitch, yaw).
        Uses ZYX convention (yaw-pitch-roll).
        
        Args:
            R: 3x3 rotation matrix
            
        Returns:
            Tuple of (roll, pitch, yaw) in radians
        """
        # Check for gimbal lock
        sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
        
        singular = sy < 1e-6
        
        if not singular:
            roll = np.arctan2(R[2, 1], R[2, 2])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw = np.arctan2(R[1, 0], R[0, 0])
        else:
            # Gimbal lock case
            roll = np.arctan2(-R[1, 2], R[1, 1])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw = 0
            logger.warning("Gimbal lock detected in rotation matrix")
        
        return roll, pitch, yaw
    
    def _euler_angles_to_rotation_matrix(
        self,
        roll: float,
        pitch: float,
        yaw: float
    ) -> np.ndarray:
        """
        Convert Euler angles to rotation matrix.
        Uses ZYX convention (yaw-pitch-roll).
        
        Args:
            roll: Roll angle in radians
            pitch: Pitch angle in radians
            yaw: Yaw angle in radians
            
        Returns:
            3x3 rotation matrix
        """
        # Roll (rotation around X-axis)
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(roll), -np.sin(roll)],
            [0, np.sin(roll), np.cos(roll)]
        ])
        
        # Pitch (rotation around Y-axis)
        Ry = np.array([
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)]
        ])
        
        # Yaw (rotation around Z-axis)
        Rz = np.array([
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw), np.cos(yaw), 0],
            [0, 0, 1]
        ])
        
        # Combined rotation: R = Rz * Ry * Rx
        R = Rz @ Ry @ Rx
        
        return R
    
    def _create_failed_result(self) -> Dict[str, Any]:
        """Create a result dictionary for failed estimation."""
        return {
            'translation': np.zeros(3),
            'rotation': np.zeros(3),
            'rotation_matrix': np.eye(3),
            'rotation_matrix_opencv': np.eye(3),
            'translation_opencv': np.zeros(3),
            'essential_matrix': None,
            'num_inliers': 0,
            'num_pose_inliers': 0,
            'success': False,
            'scale_ambiguous': True,
            'is_pure_rotation': False,
            'K': None
        }
    
    def estimate_with_uncertainty(
        self,
        points1: np.ndarray,
        points2: np.ndarray,
        K: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Estimate motion with uncertainty metrics.
        
        Args:
            points1: Matched points from first image
            points2: Matched points from second image
            K: Camera intrinsic matrix
            
        Returns:
            Dictionary with motion estimate and uncertainty metrics
        """
        result = self.estimate(points1, points2, K)
        
        if not result['success']:
            result['confidence'] = 0.0
            return result
        
        # Calculate confidence based on inlier ratio
        inlier_ratio = result['num_inliers'] / len(points1)
        
        # Calculate confidence based on number of pose inliers
        pose_confidence = min(result['num_pose_inliers'] / 100.0, 1.0)
        
        # Combined confidence
        confidence = (inlier_ratio + pose_confidence) / 2.0
        
        result['confidence'] = confidence
        result['inlier_ratio'] = inlier_ratio
        
        logger.info(f"Motion confidence: {confidence:.2f}")
        
        return result


def estimate_motion(
    points1: np.ndarray,
    points2: np.ndarray,
    K: np.ndarray
) -> Dict[str, Any]:
    """
    Convenience function to estimate 6 DoF motion.
    
    Returns poses in standard robotics coordinate convention (X-forward, Y-left, Z-up).
    
    Args:
        points1: Matched points from first image (Nx2)
        points2: Matched points from second image (Nx2)
        K: Camera intrinsic matrix (3x3)
        
    Returns:
        Dictionary with motion estimation results in standard robotics coordinate convention
    """
    estimator = MotionEstimator()
    return estimator.estimate(points1, points2, K)


def compute_transformation_matrix(
    rotation_matrix: np.ndarray,
    translation: np.ndarray
) -> np.ndarray:
    """
    Create 4x4 transformation matrix from rotation and translation.
    
    Args:
        rotation_matrix: 3x3 rotation matrix
        translation: 3D translation vector
        
    Returns:
        4x4 homogeneous transformation matrix
    """
    T = np.eye(4)
    T[:3, :3] = rotation_matrix
    T[:3, 3] = translation.flatten()
    return T

