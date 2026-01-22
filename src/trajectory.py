"""
Trajectory accumulation module for video-based motion estimation.

Maintains camera poses in world coordinates using homogeneous transforms.

Pose Composition Convention (CRITICAL - must be consistent everywhere):
--------------------------------------------------------------------
- T_cam_i_to_cam_j: transforms points FROM camera i frame TO camera j frame
- T_world_cam_i: transforms points FROM camera i frame TO world frame
- Meaning: X_world = T_world_cam @ X_cam

- Initial pose: T_world_cam_0 = identity (4x4)

- Update rule:
    T_world_cam_{i+1} = T_world_cam_i @ inv(T_cam_i_to_cam_{i+1})

- Camera center extraction:
    C = T_world_cam[:3, 3]
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import logging

from .utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TrajectoryPoint:
    """A single point in the camera trajectory."""
    frame_index: int
    x: float
    y: float
    z: float
    success: bool
    num_inliers: int
    num_pose_inliers: int
    confidence: float


class TrajectoryBuilder:
    """
    Accumulates relative poses to build a camera trajectory.
    
    Convention:
    - T_world_cam: transforms points FROM camera frame TO world frame
    - X_world = T_world_cam @ X_cam
    - Update: T_world_cam_{i+1} = T_world_cam_i @ inv(T_cam_i_to_cam_{i+1})
    - Camera center: C = T_world_cam[:3, 3]
    """
    
    def __init__(self, step_size: float = 1.0):
        """
        Initialize trajectory builder.
        
        Args:
            step_size: Fixed scale for translation (default 1.0).
                      Since monocular vision has scale ambiguity, we use
                      a fixed unit step for consistent trajectory units.
        """
        self.step_size = step_size
        self.reset()
        
        logger.info(f"Initialized TrajectoryBuilder with step_size={step_size}")
    
    def reset(self):
        """Reset trajectory to initial state (identity pose at origin)."""
        # T_world_cam_0 = identity
        self._T_world_cam = np.eye(4, dtype=np.float64)
        
        # Store trajectory points
        self._trajectory_points: List[TrajectoryPoint] = []
        
        # Statistics counters
        self._total_pairs_attempted = 0
        self._successful_poses = 0
        self._skipped_poses = 0
        
        # For computing averages
        self._inlier_counts: List[int] = []
        self._confidence_values: List[float] = []
        
        # Add initial point at origin
        self._trajectory_points.append(TrajectoryPoint(
            frame_index=0,
            x=0.0,
            y=0.0,
            z=0.0,
            success=True,
            num_inliers=0,
            num_pose_inliers=0,
            confidence=1.0
        ))
        
        logger.debug("Trajectory reset to origin")
    
    @staticmethod
    def build_transform_4x4(R: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Build 4x4 homogeneous transformation matrix from R and t.
        
        Args:
            R: 3x3 rotation matrix
            t: 3-element translation vector
            
        Returns:
            4x4 homogeneous transformation matrix:
            [[R, t],
             [0, 1]]
        """
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = np.asarray(t).flatten()
        return T
    
    def add_relative_pose(
        self,
        R: np.ndarray,
        t: np.ndarray,
        frame_index: int,
        success: bool,
        num_inliers: int = 0,
        num_pose_inliers: int = 0,
        confidence: float = 0.0
    ) -> bool:
        """
        Add a relative pose from frame i to frame i+1 and update trajectory.
        
        The relative pose T_cam_i_to_cam_j transforms points from camera i
        frame to camera j frame. This method:
        1. Builds T_cam_i_to_cam_j from R and t (with scaled translation)
        2. Updates: T_world_cam = T_world_cam @ inv(T_cam_i_to_cam_j)
        3. Extracts camera center: C = T_world_cam[:3, 3]
        
        Args:
            R: 3x3 rotation matrix (from camera i to camera j)
            t: 3-element translation vector (direction only, will be normalized and scaled)
            frame_index: Index of the target frame (frame j)
            success: Whether pose estimation succeeded
            num_inliers: Number of Essential matrix inliers
            num_pose_inliers: Number of inliers after recoverPose
            confidence: Confidence score (0.0-1.0)
            
        Returns:
            True if pose was added successfully, False if skipped due to failure
        """
        self._total_pairs_attempted += 1
        
        if not success:
            # Log failure and skip
            logger.warning(
                f"Skipping frame {frame_index}: pose estimation failed "
                f"(inliers={num_inliers}, pose_inliers={num_pose_inliers})"
            )
            self._skipped_poses += 1
            
            # Record the failure but keep previous position
            prev_point = self._trajectory_points[-1]
            self._trajectory_points.append(TrajectoryPoint(
                frame_index=frame_index,
                x=prev_point.x,
                y=prev_point.y,
                z=prev_point.z,
                success=False,
                num_inliers=num_inliers,
                num_pose_inliers=num_pose_inliers,
                confidence=confidence
            ))
            return False
        
        # Normalize translation vector and apply fixed step scale
        t = np.asarray(t).flatten()
        t_norm = np.linalg.norm(t)
        
        if t_norm < 1e-10:
            # Near-zero translation, treat as no motion
            logger.debug(f"Frame {frame_index}: near-zero translation, skipping update")
            t_scaled = np.zeros(3)
        else:
            t_normalized = t / t_norm
            t_scaled = self.step_size * t_normalized
        
        # Build relative transform T_cam_i_to_cam_j
        # This transforms points from camera i frame to camera j frame
        T_rel = self.build_transform_4x4(R, t_scaled)
        
        # Update world pose:
        # T_world_cam_{i+1} = T_world_cam_i @ inv(T_cam_i_to_cam_{i+1})
        T_rel_inv = np.linalg.inv(T_rel)
        self._T_world_cam = self._T_world_cam @ T_rel_inv
        
        # Extract camera center in world coordinates
        # C = T_world_cam[:3, 3]
        camera_center = self._T_world_cam[:3, 3].copy()
        
        # Record the trajectory point
        self._trajectory_points.append(TrajectoryPoint(
            frame_index=frame_index,
            x=camera_center[0],
            y=camera_center[1],
            z=camera_center[2],
            success=True,
            num_inliers=num_inliers,
            num_pose_inliers=num_pose_inliers,
            confidence=confidence
        ))
        
        # Update statistics
        self._successful_poses += 1
        self._inlier_counts.append(num_inliers)
        self._confidence_values.append(confidence)
        
        logger.debug(
            f"Frame {frame_index}: pose added, camera at "
            f"({camera_center[0]:.4f}, {camera_center[1]:.4f}, {camera_center[2]:.4f})"
        )
        
        return True
    
    def get_trajectory_points(self) -> List[Tuple[float, float, float]]:
        """
        Get list of camera center positions (x, y, z).
        
        Returns:
            List of (x, y, z) tuples for each trajectory point
        """
        return [(p.x, p.y, p.z) for p in self._trajectory_points]
    
    def get_successful_trajectory_points(self) -> List[Tuple[float, float, float]]:
        """
        Get list of camera center positions for successful poses only.
        
        Returns:
            List of (x, y, z) tuples for successful trajectory points
        """
        return [(p.x, p.y, p.z) for p in self._trajectory_points if p.success]
    
    def get_trajectory_data(self) -> List[Dict[str, Any]]:
        """
        Get full trajectory data suitable for CSV export.
        
        Returns:
            List of dicts with keys: frame_index, x, y, z, success, 
            num_inliers, num_pose_inliers, confidence
        """
        return [
            {
                'frame_index': p.frame_index,
                'x': p.x,
                'y': p.y,
                'z': p.z,
                'success': 1 if p.success else 0,
                'num_inliers': p.num_inliers,
                'num_pose_inliers': p.num_pose_inliers,
                'confidence': p.confidence
            }
            for p in self._trajectory_points
        ]
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get trajectory statistics.
        
        Returns:
            Dictionary with statistics:
            - total_pairs_attempted
            - successful_poses
            - skipped_poses
            - success_rate
            - average_inliers
            - average_confidence
        """
        success_rate = (
            self._successful_poses / self._total_pairs_attempted * 100
            if self._total_pairs_attempted > 0 else 0.0
        )
        
        avg_inliers = (
            np.mean(self._inlier_counts) if self._inlier_counts else 0.0
        )
        
        avg_confidence = (
            np.mean(self._confidence_values) if self._confidence_values else 0.0
        )
        
        return {
            'total_pairs_attempted': self._total_pairs_attempted,
            'successful_poses': self._successful_poses,
            'skipped_poses': self._skipped_poses,
            'success_rate': success_rate,
            'average_inliers': avg_inliers,
            'average_confidence': avg_confidence,
            'num_trajectory_points': len(self._trajectory_points)
        }
    
    def get_current_pose(self) -> np.ndarray:
        """
        Get current camera pose in world coordinates.
        
        Returns:
            4x4 homogeneous transformation matrix T_world_cam
        """
        return self._T_world_cam.copy()
    
    def set_world_pose(self, T_world_cam: np.ndarray) -> None:
        """
        Directly set the current camera pose in world coordinates.
        
        This method allows external control of the pose, useful for keyframe-based
        tracking where the absolute pose is computed relative to a keyframe origin
        rather than accumulated from relative poses.
        
        Args:
            T_world_cam: 4x4 homogeneous transformation matrix representing the
                        camera pose in world coordinates.
                        
        Note:
            This bypasses the normal pose accumulation logic. Use with caution
            and ensure the pose is consistent with the trajectory convention:
            - T_world_cam transforms points FROM camera frame TO world frame
            - X_world = T_world_cam @ X_cam
        """
        T_world_cam = np.asarray(T_world_cam, dtype=np.float64)
        
        if T_world_cam.shape != (4, 4):
            raise ValueError(f"Expected 4x4 matrix, got shape {T_world_cam.shape}")
        
        self._T_world_cam = T_world_cam.copy()
        
        logger.debug(
            f"World pose set directly to camera center at "
            f"({T_world_cam[0, 3]:.4f}, {T_world_cam[1, 3]:.4f}, {T_world_cam[2, 3]:.4f})"
        )
    
    def add_trajectory_point(
        self,
        frame_index: int,
        success: bool = True,
        num_inliers: int = 0,
        num_pose_inliers: int = 0,
        confidence: float = 0.0
    ) -> None:
        """
        Add a trajectory point at the current world pose.
        
        This method is used in keyframe-based tracking where the world pose
        is set externally via set_world_pose(), and we just need to record
        the current position in the trajectory history.
        
        Args:
            frame_index: Index of the current frame
            success: Whether pose estimation succeeded
            num_inliers: Number of Essential matrix inliers
            num_pose_inliers: Number of inliers after recoverPose
            confidence: Confidence score (0.0-1.0)
        """
        # Extract camera center from current world pose
        camera_center = self._T_world_cam[:3, 3].copy()
        
        # Record the trajectory point
        self._trajectory_points.append(TrajectoryPoint(
            frame_index=frame_index,
            x=camera_center[0],
            y=camera_center[1],
            z=camera_center[2],
            success=success,
            num_inliers=num_inliers,
            num_pose_inliers=num_pose_inliers,
            confidence=confidence
        ))
        
        # Update statistics
        if success:
            self._successful_poses += 1
            self._inlier_counts.append(num_inliers)
            self._confidence_values.append(confidence)
        else:
            self._skipped_poses += 1
        
        self._total_pairs_attempted += 1
        
        logger.debug(
            f"Frame {frame_index}: trajectory point added at "
            f"({camera_center[0]:.4f}, {camera_center[1]:.4f}, {camera_center[2]:.4f})"
        )
    
    @property
    def num_points(self) -> int:
        """Number of trajectory points."""
        return len(self._trajectory_points)
    
    def smooth_trajectory(self, window_size: int = 5) -> None:
        """
        Apply moving average smoothing to reduce trajectory noise.
        
        This is a key post-processing step for visual odometry that helps
        reduce jitter caused by noisy pose estimates.
        
        Args:
            window_size: Size of the smoothing window (odd number recommended).
                        Larger = smoother but may lose fine details.
                        Try: 3 (light), 5 (medium), 7 (heavy)
        """
        if len(self._trajectory_points) < window_size:
            logger.warning(f"Not enough points ({len(self._trajectory_points)}) for smoothing (window={window_size})")
            return
        
        # Extract coordinates from successful points only
        xs = np.array([p.x for p in self._trajectory_points])
        ys = np.array([p.y for p in self._trajectory_points])
        zs = np.array([p.z for p in self._trajectory_points])
        
        # Apply moving average (simple convolution)
        kernel = np.ones(window_size) / window_size
        
        # Pad to handle edges (use 'same' mode with reflect padding)
        pad = window_size // 2
        xs_padded = np.pad(xs, pad, mode='reflect')
        ys_padded = np.pad(ys, pad, mode='reflect')
        zs_padded = np.pad(zs, pad, mode='reflect')
        
        xs_smooth = np.convolve(xs_padded, kernel, mode='valid')
        ys_smooth = np.convolve(ys_padded, kernel, mode='valid')
        zs_smooth = np.convolve(zs_padded, kernel, mode='valid')
        
        # Update trajectory points with smoothed values
        for i, point in enumerate(self._trajectory_points):
            point.x = xs_smooth[i]
            point.y = ys_smooth[i]
            point.z = zs_smooth[i]
        
        logger.info(f"Applied moving average smoothing with window_size={window_size}")
    
    def remove_outliers(self, threshold_std: float = 2.5) -> int:
        """
        Remove outlier trajectory jumps that are likely pose estimation errors.
        
        Detects sudden jumps in position that exceed threshold_std standard
        deviations from the mean step size.
        
        Args:
            threshold_std: Number of standard deviations to consider as outlier.
                          Try: 2.0 (aggressive), 2.5 (medium), 3.0 (conservative)
        
        Returns:
            Number of outliers detected and interpolated
        """
        if len(self._trajectory_points) < 3:
            return 0
        
        # Calculate step sizes
        steps = []
        for i in range(1, len(self._trajectory_points)):
            p1 = self._trajectory_points[i-1]
            p2 = self._trajectory_points[i]
            step = np.sqrt((p2.x - p1.x)**2 + (p2.y - p1.y)**2 + (p2.z - p1.z)**2)
            steps.append(step)
        
        steps = np.array(steps)
        mean_step = np.mean(steps)
        std_step = np.std(steps)
        
        if std_step < 1e-10:
            return 0
        
        # Find outliers
        threshold = mean_step + threshold_std * std_step
        outlier_count = 0
        
        for i in range(1, len(self._trajectory_points) - 1):
            if steps[i-1] > threshold:
                # Interpolate this point from neighbors
                p_prev = self._trajectory_points[i-1]
                p_next = self._trajectory_points[i+1]
                p_curr = self._trajectory_points[i]
                
                p_curr.x = (p_prev.x + p_next.x) / 2
                p_curr.y = (p_prev.y + p_next.y) / 2
                p_curr.z = (p_prev.z + p_next.z) / 2
                
                outlier_count += 1
                logger.debug(f"Interpolated outlier at frame {p_curr.frame_index}")
        
        if outlier_count > 0:
            logger.info(f"Removed {outlier_count} outlier jumps (threshold={threshold:.2f})")
        
        return outlier_count


def save_trajectory_csv(
    trajectory_data: List[Dict[str, Any]],
    output_path: str
) -> None:
    """
    Save trajectory data to CSV file.
    
    Args:
        trajectory_data: List of dicts from TrajectoryBuilder.get_trajectory_data()
        output_path: Path to output CSV file
    """
    import csv
    from pathlib import Path
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    fieldnames = [
        'frame_index', 'x', 'y', 'z', 
        'success', 'num_inliers', 'num_pose_inliers', 'confidence'
    ]
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in trajectory_data:
            # Format floats with reasonable precision
            row_formatted = {
                'frame_index': row['frame_index'],
                'x': f"{row['x']:.6f}",
                'y': f"{row['y']:.6f}",
                'z': f"{row['z']:.6f}",
                'success': row['success'],
                'num_inliers': row['num_inliers'],
                'num_pose_inliers': row['num_pose_inliers'],
                'confidence': f"{row['confidence']:.4f}"
            }
            writer.writerow(row_formatted)
    
    logger.info(f"Saved trajectory to {output_path}")
