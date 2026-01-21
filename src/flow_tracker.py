"""
Flow-based trajectory tracker.

Instead of fixed frame intervals, this tracks the dominant motion direction
and creates discrete "steps" when enough motion has accumulated.

This approach:
1. Accumulates motion vectors over multiple frames
2. Creates a "step" when accumulated motion exceeds threshold
3. Records the direction of that step
4. Results in a trajectory that reflects the actual movement pattern

Benefits:
- More robust to noise (averages over many frames)
- Scale-independent (each step = 1 unit, regardless of actual distance)
- Better reflects the flow/pattern of movement
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import logging

from .utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class FlowStep:
    """A single step in the flow-based trajectory."""
    step_index: int
    start_frame: int
    end_frame: int
    num_frames: int
    direction: np.ndarray  # Unit vector [x, y, z] in camera coords
    direction_name: str    # "right", "left", "forward", "back", "up", "down"
    confidence: float
    avg_inliers: float


class FlowTracker:
    """
    Tracks camera motion using optical flow and creates discrete steps.
    
    Instead of accumulating noisy frame-to-frame poses, this:
    1. Tracks features using optical flow
    2. Accumulates motion vectors
    3. When motion exceeds threshold, creates a "step" in that direction
    """
    
    def __init__(
        self,
        motion_threshold: float = 15.0,  # Lowered default for better sensitivity
        min_features: int = 50,
        feature_params: Optional[dict] = None,
        lk_params: Optional[dict] = None,
        adaptive: bool = False
    ):
        """
        Initialize flow tracker.
        
        Args:
            motion_threshold: Accumulated pixel motion to trigger a step.
                             Lower = more sensitive (catches small movements)
                             Higher = less sensitive (only big movements)
                             Recommended: 10-20 for fast motion, 30-50 for slow
            min_features: Minimum features to track
            feature_params: Parameters for cv2.goodFeaturesToTrack
            lk_params: Parameters for cv2.calcOpticalFlowPyrLK
            adaptive: If True, auto-adjusts threshold based on motion speed
        """
        self.motion_threshold = motion_threshold
        self.min_features = min_features
        self.adaptive = adaptive
        
        # Feature detection parameters
        self.feature_params = feature_params or dict(
            maxCorners=500,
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
        
        # State
        self.steps: List[FlowStep] = []
        self.accumulated_motion = np.zeros(2)  # [dx, dy] in pixels
        self.accumulated_frames = 0
        self.step_start_frame = 0
        
        logger.info(f"FlowTracker initialized with motion_threshold={motion_threshold}px")
    
    def _detect_features(self, gray: np.ndarray) -> np.ndarray:
        """Detect good features to track."""
        features = cv2.goodFeaturesToTrack(gray, **self.feature_params)
        if features is None:
            return np.array([])
        return features
    
    def _track_features(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        prev_points: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Track features using Lucas-Kanade optical flow.
        
        Returns:
            Tuple of (prev_points_good, curr_points_good, status)
        """
        if len(prev_points) == 0:
            return np.array([]), np.array([]), np.array([])
        
        # Forward tracking
        curr_points, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, prev_points, None, **self.lk_params
        )
        
        # Backward tracking for verification
        prev_points_back, status_back, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray, prev_gray, curr_points, None, **self.lk_params
        )
        
        # Check forward-backward consistency
        if prev_points_back is not None:
            diff = np.abs(prev_points - prev_points_back).reshape(-1, 2).max(axis=1)
            status = status & (diff < 1.0).reshape(-1, 1).astype(np.uint8)
        
        # Filter good points
        status = status.flatten()
        good_mask = status == 1
        
        prev_good = prev_points[good_mask]
        curr_good = curr_points[good_mask]
        
        return prev_good, curr_good, status
    
    def _analyze_flow_field(
        self, 
        prev_points: np.ndarray, 
        curr_points: np.ndarray,
        image_center: Tuple[float, float]
    ) -> Dict[str, float]:
        """
        Analyze optical flow field to decompose into translation, expansion, and rotation.
        
        This detects:
        - Translation (left/right/up/down): uniform flow direction
        - Expansion (forward): flow radiates outward from center
        - Contraction (backward): flow converges toward center
        - Rotation (yaw): flow rotates around center
        
        Returns:
            Dict with 'translation_x', 'translation_y', 'expansion', 'rotation'
        """
        if len(prev_points) < 10:
            return {'translation_x': 0, 'translation_y': 0, 'expansion': 0, 'rotation': 0}
        
        prev_pts = prev_points.reshape(-1, 2)
        curr_pts = curr_points.reshape(-1, 2)
        flow = curr_pts - prev_pts  # [N, 2]
        
        cx, cy = image_center
        
        # 1. Translation: median flow (robust to outliers)
        translation_x = np.median(flow[:, 0])
        translation_y = np.median(flow[:, 1])
        
        # 2. Expansion/Contraction: radial component of flow
        # For each point, compute radial direction from center
        radial_dirs = prev_pts - np.array([cx, cy])
        radial_dists = np.linalg.norm(radial_dirs, axis=1, keepdims=True)
        radial_dists = np.maximum(radial_dists, 1e-6)  # Avoid division by zero
        radial_unit = radial_dirs / radial_dists
        
        # Project flow onto radial direction
        # Positive = expansion (forward), Negative = contraction (backward)
        radial_flow = np.sum(flow * radial_unit, axis=1)
        
        # Weight by distance from center (points farther from center have stronger expansion signal)
        weights = radial_dists.flatten() / (radial_dists.max() + 1e-6)
        expansion = np.average(radial_flow, weights=weights)
        
        # 3. Rotation: tangential component of flow
        # Tangent is perpendicular to radial: rotate 90 degrees
        tangent_unit = np.column_stack([-radial_unit[:, 1], radial_unit[:, 0]])
        
        # Project flow onto tangent direction
        # Positive = counterclockwise, Negative = clockwise
        tangent_flow = np.sum(flow * tangent_unit, axis=1)
        rotation = np.average(tangent_flow, weights=weights)
        
        return {
            'translation_x': translation_x,
            'translation_y': translation_y,
            'expansion': expansion,
            'rotation': rotation
        }
    
    def _compute_motion_direction(
        self, 
        flow_analysis: Dict[str, float],
        accumulated_expansion: float,
        accumulated_rotation: float
    ) -> Tuple[np.ndarray, str, bool]:
        """
        Determine dominant motion direction from flow analysis.
        
        Uses all components to determine the actual camera motion:
        - Translation in image → opposite camera translation
        - Expansion → forward motion
        - Contraction → backward motion
        - Rotation → filtered out (not a translation step)
        
        Returns:
            (direction_3d, direction_name, is_pure_rotation)
        """
        tx = flow_analysis['translation_x']
        ty = flow_analysis['translation_y']
        expansion = accumulated_expansion
        rotation = abs(accumulated_rotation)
        
        # Compute magnitudes
        trans_mag = np.sqrt(tx**2 + ty**2)
        expansion_mag = abs(expansion)
        
        # Check if this is pure rotation (skip as a step)
        # If rotation dominates and translation/expansion are small
        rotation_threshold = 5.0  # pixels of tangential flow
        if rotation > rotation_threshold and rotation > trans_mag and rotation > expansion_mag:
            return np.array([0, 0, 0]), "rotation", True
        
        # Determine dominant translation component
        # Forward/backward (expansion) vs left/right/up/down (translation)
        
        # Scale expansion to be comparable with translation
        # Expansion is typically smaller in pixel magnitude
        expansion_scale = 3.0  # Expansion of 10px ≈ translation of 30px
        scaled_expansion = expansion_mag * expansion_scale
        
        abs_tx, abs_ty = abs(tx), abs(ty)
        
        # Find the dominant direction
        components = [
            (abs_tx, 'horizontal'),
            (abs_ty, 'vertical'),
            (scaled_expansion, 'depth')
        ]
        dominant = max(components, key=lambda x: x[0])
        
        if dominant[1] == 'horizontal':
            # Left/Right motion
            if tx > 0:
                # Features moved right → camera moved left
                return np.array([-1, 0, 0]), "left", False
            else:
                return np.array([1, 0, 0]), "right", False
                
        elif dominant[1] == 'vertical':
            # Up/Down motion
            if ty > 0:
                # Features moved down → camera moved up
                return np.array([0, -1, 0]), "up", False
            else:
                return np.array([0, 1, 0]), "down", False
                
        else:  # depth
            # Forward/Backward motion
            if expansion > 0:
                # Features expanding → camera moving forward
                return np.array([0, 0, 1]), "forward", False
            else:
                # Features contracting → camera moving backward
                return np.array([0, 0, -1]), "backward", False
    
    def _add_step(
        self,
        end_frame: int,
        direction: np.ndarray,
        direction_name: str,
        confidence: float,
        avg_inliers: float
    ):
        """Add a completed step to the trajectory."""
        step = FlowStep(
            step_index=len(self.steps),
            start_frame=self.step_start_frame,
            end_frame=end_frame,
            num_frames=self.accumulated_frames,
            direction=direction,
            direction_name=direction_name,
            confidence=confidence,
            avg_inliers=avg_inliers
        )
        self.steps.append(step)
        
        logger.info(
            f"Step {step.step_index}: frames {step.start_frame}-{step.end_frame} "
            f"({step.num_frames} frames) → {direction_name}"
        )
        
        # Reset accumulator
        self.accumulated_motion = np.zeros(2)
        self.accumulated_frames = 0
        self.step_start_frame = end_frame
    
    def process_video(
        self,
        video_path: str,
        max_frames: Optional[int] = None,
        visualize: bool = False
    ) -> List[FlowStep]:
        """
        Process video and extract flow-based trajectory steps.
        
        Uses full 6 DoF flow analysis:
        - Translation (left/right/up/down)
        - Expansion/contraction (forward/backward)
        - Rotation (filtered out, not added as steps)
        
        Args:
            video_path: Path to video file
            max_frames: Maximum frames to process
            visualize: Show video with tracking overlay
            
        Returns:
            List of FlowStep objects
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Image center for expansion/rotation analysis
        image_center = (width / 2, height / 2)
        
        logger.info(f"Processing video: {total_frames} frames at {fps:.1f} FPS, {width}x{height}")
        
        # Read first frame
        ret, prev_frame = cap.read()
        if not ret:
            raise ValueError("Could not read first frame")
        
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        prev_points = self._detect_features(prev_gray)
        
        self.step_start_frame = 0
        frame_idx = 0
        inlier_counts = []
        
        # Accumulators for all motion components
        accumulated_translation = np.zeros(2)  # [tx, ty]
        accumulated_expansion = 0.0
        accumulated_rotation = 0.0
        
        # Track last flow analysis for the step
        last_flow_analysis = None
        
        while True:
            ret, curr_frame = cap.read()
            if not ret:
                break
            
            frame_idx += 1
            if max_frames and frame_idx >= max_frames:
                break
            
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            
            # Track features
            prev_good, curr_good, status = self._track_features(
                prev_gray, curr_gray, prev_points
            )
            
            if len(prev_good) < self.min_features:
                # Re-detect features
                prev_points = self._detect_features(curr_gray)
                prev_gray = curr_gray
                continue
            
            # Analyze flow field (full 6 DoF)
            flow_analysis = self._analyze_flow_field(prev_good, curr_good, image_center)
            last_flow_analysis = flow_analysis
            
            # Accumulate all components
            accumulated_translation[0] += flow_analysis['translation_x']
            accumulated_translation[1] += flow_analysis['translation_y']
            accumulated_expansion += flow_analysis['expansion']
            accumulated_rotation += flow_analysis['rotation']
            self.accumulated_frames += 1
            inlier_counts.append(len(prev_good))
            
            # Compute total motion magnitude (consider all components)
            trans_mag = np.linalg.norm(accumulated_translation)
            expansion_mag = abs(accumulated_expansion) * 3.0  # Scale expansion
            total_motion = max(trans_mag, expansion_mag)
            
            # Check if we've accumulated enough motion for a step
            if total_motion >= self.motion_threshold:
                # Determine motion direction using full analysis
                flow_summary = {
                    'translation_x': accumulated_translation[0],
                    'translation_y': accumulated_translation[1],
                    'expansion': accumulated_expansion,
                    'rotation': accumulated_rotation
                }
                
                direction, direction_name, is_rotation = self._compute_motion_direction(
                    flow_summary,
                    accumulated_expansion,
                    accumulated_rotation
                )
                
                confidence = min(len(prev_good) / self.min_features, 1.0)
                avg_inliers = np.mean(inlier_counts) if inlier_counts else 0
                
                # Only add translation steps (skip pure rotations)
                if not is_rotation:
                    self._add_step(
                        end_frame=frame_idx,
                        direction=direction,
                        direction_name=direction_name,
                        confidence=confidence,
                        avg_inliers=avg_inliers
                    )
                else:
                    logger.debug(f"Frame {frame_idx}: Skipping pure rotation")
                
                # Reset accumulators
                accumulated_translation = np.zeros(2)
                accumulated_expansion = 0.0
                accumulated_rotation = 0.0
                inlier_counts = []
            
            # Visualization
            if visualize:
                vis_frame = curr_frame.copy()
                
                # Draw flow vectors
                for p1, p2 in zip(prev_good.reshape(-1, 2), curr_good.reshape(-1, 2)):
                    cv2.line(vis_frame, tuple(p1.astype(int)), tuple(p2.astype(int)), (0, 255, 0), 1)
                    cv2.circle(vis_frame, tuple(p2.astype(int)), 3, (0, 0, 255), -1)
                
                # Draw image center
                cv2.circle(vis_frame, (int(image_center[0]), int(image_center[1])), 5, (255, 0, 0), -1)
                
                # Info overlay
                cv2.putText(vis_frame, f"Frame: {frame_idx}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(vis_frame, f"Trans: {trans_mag:.1f}px", (10, 55),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(vis_frame, f"Expand: {accumulated_expansion:.1f}px", (10, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(vis_frame, f"Rotate: {accumulated_rotation:.1f}px", (10, 105),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(vis_frame, f"Steps: {len(self.steps)}", (10, 130),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                cv2.imshow('Flow Tracking', vis_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            # Update for next iteration
            prev_gray = curr_gray
            
            # Re-detect features periodically or when count is low
            if len(curr_good) < self.min_features or frame_idx % 30 == 0:
                prev_points = self._detect_features(curr_gray)
            else:
                prev_points = curr_good.reshape(-1, 1, 2)
            
            # Progress
            if frame_idx % 100 == 0:
                logger.info(f"Processed {frame_idx}/{total_frames} frames, {len(self.steps)} steps")
        
        cap.release()
        if visualize:
            cv2.destroyAllWindows()
        
        # Handle remaining accumulated motion
        trans_mag = np.linalg.norm(accumulated_translation)
        expansion_mag = abs(accumulated_expansion) * 3.0
        total_motion = max(trans_mag, expansion_mag)
        
        if self.accumulated_frames > 0 and total_motion > self.motion_threshold / 2:
            flow_summary = {
                'translation_x': accumulated_translation[0],
                'translation_y': accumulated_translation[1],
                'expansion': accumulated_expansion,
                'rotation': accumulated_rotation
            }
            direction, direction_name, is_rotation = self._compute_motion_direction(
                flow_summary, accumulated_expansion, accumulated_rotation
            )
            if not is_rotation:
                self._add_step(
                    end_frame=frame_idx,
                    direction=direction,
                    direction_name=direction_name,
                    confidence=0.5,
                    avg_inliers=np.mean(inlier_counts) if inlier_counts else 0
                )
        
        logger.info(f"Completed: {len(self.steps)} steps from {frame_idx} frames")
        return self.steps
    
    def get_trajectory_data(self) -> List[Dict[str, Any]]:
        """
        Convert steps to trajectory data for plotting.
        
        Each step moves 1 unit in its direction.
        """
        trajectory = []
        position = np.array([0.0, 0.0, 0.0])
        
        # Add starting point
        trajectory.append({
            'step_index': -1,
            'frame_index': 0,
            'x': 0.0,
            'y': 0.0,
            'z': 0.0,
            'direction': 'start',
            'num_frames': 0,
            'success': 1,
            'confidence': 1.0
        })
        
        for step in self.steps:
            # Move 1 unit in the step direction
            position = position + step.direction
            
            trajectory.append({
                'step_index': step.step_index,
                'frame_index': step.end_frame,
                'x': position[0],
                'y': position[1],
                'z': position[2],
                'direction': step.direction_name,
                'num_frames': step.num_frames,
                'success': 1,
                'confidence': step.confidence
            })
        
        return trajectory
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get tracking statistics."""
        if not self.steps:
            return {'num_steps': 0}
        
        return {
            'num_steps': len(self.steps),
            'total_frames': self.steps[-1].end_frame if self.steps else 0,
            'avg_frames_per_step': np.mean([s.num_frames for s in self.steps]),
            'direction_counts': {
                d: sum(1 for s in self.steps if s.direction_name == d)
                for d in ['left', 'right', 'up', 'down', 'forward', 'backward']
            }
        }


def save_flow_trajectory_csv(trajectory_data: List[Dict], output_path: str):
    """Save flow trajectory to CSV."""
    import csv
    from pathlib import Path
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    fieldnames = ['step_index', 'frame_index', 'x', 'y', 'z', 'direction', 'num_frames', 'confidence']
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in trajectory_data:
            writer.writerow({k: row.get(k, '') for k in fieldnames})
    
    logger.info(f"Saved flow trajectory to {output_path}")
