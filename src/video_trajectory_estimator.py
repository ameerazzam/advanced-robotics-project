"""
Improved video trajectory estimation with focus on smooth translation tracking.

This module implements a robust visual odometry pipeline specifically designed for
monocular video that produces smooth, interpretable translation trajectories while
de-emphasizing small rotations (hand shake).

Key improvements:
- Optical flow-based feature tracking (more robust than descriptor matching)
- Robust essential matrix estimation with quality filtering
- Translation-focused motion estimation (rotation de-emphasized)
- Adaptive scale heuristics based on optical flow magnitude
- Temporal smoothing with configurable filters
- Intelligent keyframe selection
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import logging

from .utils.logger import get_logger
from .core.motion_estimator import MotionEstimator
from .core.camera_calibration import CameraCalibration, create_calibration
from .trajectory import TrajectoryBuilder

logger = get_logger(__name__)


@dataclass
class FrameMotion:
    """Motion estimate for a single frame."""
    frame_index: int
    translation: np.ndarray  # 3D translation direction (unit vector)
    translation_magnitude: float  # Estimated scale for this step
    rotation: np.ndarray  # Rotation matrix (3x3)
    num_inliers: int
    num_pose_inliers: int
    confidence: float
    success: bool
    is_keyframe: bool


class VideoTrajectoryEstimator:
    """
    Improved video trajectory estimator with focus on smooth translation tracking.
    
    This class implements a complete visual odometry pipeline optimized for:
    - Smooth, interpretable translation trajectories
    - Robustness to hand shake and small rotations
    - Efficient keyframe-based processing
    - Temporal smoothing for clean output
    """
    
    def __init__(
        self,
        calibration: Optional[CameraCalibration] = None,
        min_inliers: int = 20,
        keyframe_motion_threshold: float = 30.0,  # pixels
        keyframe_min_frames: int = 10,
        smoothing_window: int = 7,
        scale_method: str = 'flow_magnitude',  # 'flow_magnitude', 'fixed', 'adaptive'
        fixed_step_size: float = 1.0,
        rotation_weight: float = 0.3,  # Lower = de-emphasize rotation more
        dominant_direction_threshold: float = 0.6,  # If one axis > this % of total, filter others
        feature_params: Optional[dict] = None,
        lk_params: Optional[dict] = None
    ):
        """
        Initialize the video trajectory estimator.
        
        Args:
            calibration: Camera calibration object. If None, will use generic calibration.
            min_inliers: Minimum inliers required for valid pose estimation.
            keyframe_motion_threshold: Pixel motion threshold to trigger keyframe switch.
            keyframe_min_frames: Minimum frames between keyframe switches.
            smoothing_window: Window size for temporal smoothing (odd number recommended).
            scale_method: Method for estimating translation scale:
                - 'flow_magnitude': Use median optical flow magnitude
                - 'fixed': Use fixed step size
                - 'adaptive': Adaptive based on flow and inlier count
            fixed_step_size: Fixed step size when scale_method='fixed'.
            rotation_weight: Weight for rotation in world frame transformation (0-1).
                            Lower values de-emphasize rotation more.
            dominant_direction_threshold: If one axis dominates (> this fraction of total magnitude),
                                         filter out smaller components. Range: 0.0-1.0.
                                         Higher = more aggressive filtering (default: 0.6 = 60%).
                                         Set to 0.0 to disable dominant direction filtering.
            feature_params: Parameters for cv2.goodFeaturesToTrack.
            lk_params: Parameters for cv2.calcOpticalFlowPyrLK.
        """
        self.calibration = calibration or create_calibration()
        self.min_inliers = min_inliers
        self.keyframe_motion_threshold = keyframe_motion_threshold
        self.keyframe_min_frames = keyframe_min_frames
        self.smoothing_window = smoothing_window
        self.scale_method = scale_method
        self.fixed_step_size = fixed_step_size
        self.rotation_weight = rotation_weight
        self.dominant_direction_threshold = dominant_direction_threshold
        
        # Feature detection parameters
        self.feature_params = feature_params or dict(
            maxCorners=1000,
            qualityLevel=0.01,
            minDistance=10,
            blockSize=7
        )
        
        # Lucas-Kanade optical flow parameters
        self.lk_params = lk_params or dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )
        
        # Motion estimator
        self.motion_estimator = MotionEstimator(calibration=self.calibration)
        
        # Trajectory builder
        self.trajectory_builder = TrajectoryBuilder(step_size=1.0)
        
        # State
        self.motions: List[FrameMotion] = []
        
        logger.info(
            f"Initialized VideoTrajectoryEstimator: "
            f"min_inliers={min_inliers}, keyframe_threshold={keyframe_motion_threshold}px, "
            f"smoothing={smoothing_window}, scale_method={scale_method}, "
            f"dominant_direction_threshold={dominant_direction_threshold}"
        )
    
    def _detect_features(self, gray: np.ndarray) -> np.ndarray:
        """Detect good features to track using Shi-Tomasi corner detector."""
        features = cv2.goodFeaturesToTrack(gray, **self.feature_params)
        if features is None:
            return np.array([])
        return features.reshape(-1, 2)
    
    def _track_features(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        prev_points: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Track features using Lucas-Kanade optical flow with forward-backward verification.
        
        Returns:
            Tuple of (prev_points_good, curr_points_good, flow_magnitudes)
        """
        if len(prev_points) == 0:
            return np.array([]), np.array([]), np.array([])
        
        # Reshape for OpenCV
        prev_points_cv = prev_points.reshape(-1, 1, 2).astype(np.float32)
        
        # Forward tracking
        curr_points, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, prev_points_cv, None, **self.lk_params
        )
        
        # Backward tracking for verification
        prev_points_back, status_back, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray, prev_gray, curr_points, None, **self.lk_params
        )
        
        # Check forward-backward consistency
        if prev_points_back is not None:
            diff = np.abs(prev_points_cv - prev_points_back).reshape(-1, 2)
            max_diff = np.max(diff, axis=1)
            status = status.flatten() & (max_diff < 1.0)
        else:
            status = status.flatten()
        
        # Filter good points
        good_mask = status == 1
        prev_good = prev_points[good_mask]
        curr_good = curr_points.reshape(-1, 2)[good_mask]
        
        # Compute flow magnitudes
        flow_vectors = curr_good - prev_good
        flow_magnitudes = np.linalg.norm(flow_vectors, axis=1)
        
        return prev_good, curr_good, flow_magnitudes
    
    def _estimate_relative_pose(
        self,
        points1: np.ndarray,
        points2: np.ndarray,
        flow_magnitudes: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Estimate relative pose between two frames using essential matrix.
        
        Args:
            points1: Points in first frame (Nx2)
            points2: Points in second frame (Nx2)
            flow_magnitudes: Optional flow magnitudes for scale estimation
            
        Returns:
            Dictionary with pose estimation results
        """
        if len(points1) < 8:
            return {
                'success': False,
                'translation': np.zeros(3),
                'rotation': np.eye(3),
                'num_inliers': 0,
                'num_pose_inliers': 0,
                'confidence': 0.0,
                'translation_magnitude': 0.0
            }
        
        K = self.calibration.get_intrinsic_matrix()
        
        # Estimate motion using motion estimator
        motion_result = self.motion_estimator.estimate(points1, points2, K)
        
        if not motion_result['success']:
            return {
                'success': False,
                'translation': np.zeros(3),
                'rotation': motion_result.get('rotation_matrix', np.eye(3)),
                'num_inliers': motion_result.get('num_inliers', 0),
                'num_pose_inliers': motion_result.get('num_pose_inliers', 0),
                'confidence': motion_result.get('confidence', 0.0),
                'translation_magnitude': 0.0
            }
        
        # Extract translation direction (unit vector)
        translation = motion_result['translation']
        translation_norm = np.linalg.norm(translation)
        if translation_norm < 1e-10:
            translation_unit = np.zeros(3)
            translation_magnitude = 0.0
        else:
            translation_unit = translation / translation_norm
            
            # Estimate translation magnitude based on scale method
            if self.scale_method == 'fixed':
                translation_magnitude = self.fixed_step_size
            elif self.scale_method == 'flow_magnitude' and flow_magnitudes is not None:
                # Use median flow magnitude as scale indicator
                median_flow = np.median(flow_magnitudes)
                # Normalize to reasonable step size (flow is in pixels, convert to units)
                # Typical flow for small motion: 5-20 pixels
                translation_magnitude = median_flow / 10.0  # Scale factor
                translation_magnitude = np.clip(translation_magnitude, 0.1, 2.0)
            elif self.scale_method == 'adaptive':
                # Adaptive: combine flow magnitude and inlier count
                if flow_magnitudes is not None:
                    median_flow = np.median(flow_magnitudes)
                    inlier_factor = min(motion_result['num_inliers'] / 50.0, 1.0)
                    translation_magnitude = (median_flow / 10.0) * (0.5 + 0.5 * inlier_factor)
                    translation_magnitude = np.clip(translation_magnitude, 0.1, 2.0)
                else:
                    translation_magnitude = self.fixed_step_size
            else:
                translation_magnitude = self.fixed_step_size
        
        return {
            'success': True,
            'translation': translation_unit,
            'rotation': motion_result['rotation_matrix'],
            'num_inliers': motion_result['num_inliers'],
            'num_pose_inliers': motion_result.get('num_pose_inliers', motion_result['num_inliers']),
            'confidence': motion_result.get('confidence', 0.0),
            'translation_magnitude': translation_magnitude
        }
    
    def _transform_to_world_frame(
        self,
        translation: np.ndarray,
        rotation: np.ndarray,
        accumulated_rotation: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform translation to world frame while de-emphasizing rotation.
        
        Args:
            translation: Translation direction in camera frame (unit vector)
            rotation: Rotation from prev to curr frame
            accumulated_rotation: Accumulated rotation from start
            
        Returns:
            Tuple of (translation_world, new_accumulated_rotation)
        """
        # Update accumulated rotation (weighted to de-emphasize small rotations)
        # For small rotations, we blend with identity
        rotation_angle = np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))
        
        if rotation_angle < 0.1:  # Small rotation (< ~6 degrees)
            # Blend rotation with identity based on rotation_weight
            blended_rotation = (
                self.rotation_weight * rotation +
                (1 - self.rotation_weight) * np.eye(3)
            )
        else:
            blended_rotation = rotation
        
        # Update accumulated rotation
        new_accumulated_rotation = accumulated_rotation @ blended_rotation
        
        # Transform translation to world frame
        translation_world = accumulated_rotation @ translation
        
        # Apply dominant direction filtering if enabled
        if self.dominant_direction_threshold > 0.0:
            translation_world = self._filter_dominant_direction(translation_world)
        
        return translation_world, new_accumulated_rotation
    
    def _filter_dominant_direction(self, translation: np.ndarray) -> np.ndarray:
        """
        Filter translation to keep only dominant direction, suppressing noise in other axes.
        
        If one axis dominates (e.g., moving left), small components in other axes
        (e.g., up/down shake) are filtered out.
        
        Args:
            translation: Translation vector (3D)
            
        Returns:
            Filtered translation vector
        """
        # Compute absolute magnitudes for each axis
        abs_translation = np.abs(translation)
        total_magnitude = np.linalg.norm(abs_translation)
        
        if total_magnitude < 1e-10:
            return translation
        
        # Compute percentage contribution of each axis
        percentages = abs_translation / (total_magnitude + 1e-10)
        
        # Find dominant axis
        dominant_idx = np.argmax(percentages)
        dominant_percentage = percentages[dominant_idx]
        
        # If one axis dominates above threshold, zero out other axes
        if dominant_percentage >= self.dominant_direction_threshold:
            filtered_translation = np.zeros_like(translation)
            filtered_translation[dominant_idx] = translation[dominant_idx]
            
            logger.debug(
                f"Dominant direction filter: axis {dominant_idx} dominates "
                f"({dominant_percentage*100:.1f}%), filtering other axes"
            )
            
            return filtered_translation
        
        # If no clear dominant direction, return original (or apply soft filtering)
        # Option: Apply soft filtering - reduce non-dominant components
        # This is less aggressive than zeroing them out
        if dominant_percentage > 0.4:  # At least 40% dominant
            # Reduce non-dominant components by a factor
            reduction_factor = 0.3  # Keep 30% of non-dominant components
            filtered_translation = translation.copy()
            for i in range(3):
                if i != dominant_idx:
                    filtered_translation[i] *= reduction_factor
            
            return filtered_translation
        
        # No clear dominant direction, return original
        return translation
    
    def process_video(
        self,
        video_path: str,
        max_frames: Optional[int] = None,
        visualize: bool = False
    ) -> List[FrameMotion]:
        """
        Process video and estimate smooth translation trajectory.
        
        Args:
            video_path: Path to video file
            max_frames: Maximum frames to process
            visualize: Show tracking visualization
            
        Returns:
            List of FrameMotion objects
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Update calibration if needed
        if self.calibration.is_generic() or self.calibration.fx is None:
            self.calibration.update_from_image_size(width, height)
        
        logger.info(
            f"Processing video: {total_frames} frames at {fps:.1f} FPS, {width}x{height}"
        )
        
        # Read first frame
        ret, prev_frame = cap.read()
        if not ret:
            raise ValueError("Could not read first frame")
        
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        prev_points = self._detect_features(prev_gray)
        
        # Keyframe state
        keyframe_gray = prev_gray.copy()
        keyframe_points = prev_points.copy()
        keyframe_index = 0
        frames_since_keyframe = 0
        
        # Accumulated rotation (for world frame transformation)
        accumulated_rotation = np.eye(3)
        
        # Trajectory builder
        self.trajectory_builder.reset()
        
        frame_idx = 0
        self.motions = []
        
        while True:
            ret, curr_frame = cap.read()
            if not ret:
                break
            
            frame_idx += 1
            if max_frames and frame_idx >= max_frames:
                break
            
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            
            # Track features from keyframe
            prev_track, curr_track, flow_magnitudes = self._track_features(
                keyframe_gray, curr_gray, keyframe_points
            )
            
            # Check if we need to switch keyframe
            need_keyframe_switch = False
            if len(prev_track) < self.min_inliers:
                need_keyframe_switch = True
                logger.debug(f"Frame {frame_idx}: Switching keyframe (low features: {len(prev_track)})")
            elif frames_since_keyframe >= self.keyframe_min_frames:
                # Check motion magnitude
                if len(flow_magnitudes) > 0:
                    median_flow = np.median(flow_magnitudes)
                    if median_flow > self.keyframe_motion_threshold:
                        need_keyframe_switch = True
                        logger.debug(
                            f"Frame {frame_idx}: Switching keyframe "
                            f"(high motion: {median_flow:.1f}px > {self.keyframe_motion_threshold}px)"
                        )
            
            # Switch keyframe if needed
            if need_keyframe_switch and frames_since_keyframe >= self.keyframe_min_frames:
                # Use previous frame as new keyframe
                keyframe_gray = prev_gray.copy()
                keyframe_points = self._detect_features(keyframe_gray)
                keyframe_index = frame_idx - 1
                frames_since_keyframe = 0
                
                # Re-track from new keyframe
                prev_track, curr_track, flow_magnitudes = self._track_features(
                    keyframe_gray, curr_gray, keyframe_points
                )
            
            # Estimate pose
            motion_data = self._estimate_relative_pose(
                prev_track, curr_track, flow_magnitudes
            )
            
            # Create FrameMotion object
            frame_motion = FrameMotion(
                frame_index=frame_idx,
                translation=motion_data['translation'],
                translation_magnitude=motion_data['translation_magnitude'],
                rotation=motion_data['rotation'],
                num_inliers=motion_data['num_inliers'],
                num_pose_inliers=motion_data['num_pose_inliers'],
                confidence=motion_data['confidence'],
                success=motion_data['success'] and motion_data['num_inliers'] >= self.min_inliers,
                is_keyframe=(keyframe_index == frame_idx)
            )
            
            # If successful, transform to world frame and accumulate
            if frame_motion.success:
                translation_world, accumulated_rotation = self._transform_to_world_frame(
                    frame_motion.translation,
                    frame_motion.rotation,
                    accumulated_rotation
                )
                
                # Trajectory builder normalizes t then scales by step_size.
                # So we pass the direction and set step_size to our computed magnitude
                translation_direction = translation_world
                
                # Temporarily set step_size to use our computed magnitude
                original_step_size = self.trajectory_builder.step_size
                self.trajectory_builder.step_size = frame_motion.translation_magnitude
                
                # Add to trajectory
                self.trajectory_builder.add_relative_pose(
                    R=frame_motion.rotation,
                    t=translation_direction,
                    frame_index=frame_idx,
                    success=True,
                    num_inliers=frame_motion.num_inliers,
                    num_pose_inliers=frame_motion.num_pose_inliers,
                    confidence=frame_motion.confidence
                )
                
                # Restore original step_size
                self.trajectory_builder.step_size = original_step_size
            else:
                # Record failure
                self.trajectory_builder.add_relative_pose(
                    R=np.eye(3),
                    t=np.zeros(3),
                    frame_index=frame_idx,
                    success=False,
                    num_inliers=frame_motion.num_inliers,
                    num_pose_inliers=frame_motion.num_pose_inliers,
                    confidence=frame_motion.confidence
                )
            
            self.motions.append(frame_motion)
            frames_since_keyframe += 1
            
            # Update for next iteration
            prev_gray = curr_gray
            
            # Re-detect features periodically
            if len(curr_track) < self.min_inliers or frame_idx % 30 == 0:
                prev_points = self._detect_features(curr_gray)
            else:
                prev_points = curr_track
            
            # Visualization
            if visualize:
                vis_frame = curr_frame.copy()
                
                # Draw tracked points
                for p1, p2 in zip(prev_track, curr_track):
                    cv2.line(vis_frame, tuple(p1.astype(int)), tuple(p2.astype(int)), (0, 255, 0), 1)
                    cv2.circle(vis_frame, tuple(p2.astype(int)), 3, (0, 0, 255), -1)
                
                # Info overlay
                cv2.putText(vis_frame, f"Frame: {frame_idx}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(vis_frame, f"Features: {len(curr_track)}", (10, 55),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(vis_frame, f"Keyframe: {keyframe_index}", (10, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                cv2.imshow('Video Trajectory Tracking', vis_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            # Progress
            if frame_idx % 100 == 0:
                logger.info(
                    f"Processed {frame_idx}/{total_frames} frames, "
                    f"{sum(1 for m in self.motions if m.success)} successful"
                )
        
        cap.release()
        if visualize:
            cv2.destroyAllWindows()
        
        logger.info(
            f"Completed: {len(self.motions)} frames processed, "
            f"{sum(1 for m in self.motions if m.success)} successful"
        )
        
        return self.motions
    
    def get_trajectory(self, apply_smoothing: bool = True) -> List[Dict[str, Any]]:
        """
        Get trajectory data with optional smoothing.
        
        Args:
            apply_smoothing: Whether to apply temporal smoothing
            
        Returns:
            List of trajectory data dictionaries
        """
        if apply_smoothing and self.smoothing_window > 1:
            # Apply smoothing
            self.trajectory_builder.smooth_trajectory(window_size=self.smoothing_window)
            
            # Remove outliers
            self.trajectory_builder.remove_outliers(threshold_std=2.5)
        
        # Get base trajectory data
        trajectory_data = self.trajectory_builder.get_trajectory_data()
        
        # Add keyframe information
        # Create a mapping from frame_index to is_keyframe
        keyframe_map = {m.frame_index: m.is_keyframe for m in self.motions}
        
        # Add keyframe flag to each trajectory point
        for point in trajectory_data:
            point['is_keyframe'] = keyframe_map.get(point['frame_index'], False)
        
        return trajectory_data
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get processing statistics."""
        stats = self.trajectory_builder.get_statistics()
        stats['num_keyframes'] = sum(1 for m in self.motions if m.is_keyframe)
        stats['total_frames'] = len(self.motions)
        return stats
