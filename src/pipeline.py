"""
Main pipeline orchestrator for 6 DoF motion estimation.
"""

import numpy as np
from typing import Union, Tuple, Optional, Dict, Any, List
from pathlib import Path
import logging
import cv2

from .utils.image_loader import ImageLoader
from .utils.logger import get_logger
from .core.feature_extractor import FeatureExtractor
from .core.feature_matcher import FeatureMatcher
from .core.motion_estimator import MotionEstimator
from .core.camera_calibration import CameraCalibration, create_calibration

logger = get_logger(__name__)


class MotionEstimationPipeline:
    """
    Complete pipeline for 6 DoF camera motion estimation.
    Orchestrates image loading, feature extraction, matching, and motion estimation.
    """
    
    def __init__(
        self,
        feature_extractor: str = "sift",
        matcher_type: str = "flann",
        max_features: int = 5000,
        ratio_threshold: float = 0.75,
        camera_params: Optional[Dict[str, float]] = None,
        focal_length_factor: float = 1.2,
        grayscale: bool = False,
        target_size: Optional[Tuple[int, int]] = None,
        **kwargs
    ):
        """
        Initialize the motion estimation pipeline.
        
        Args:
            feature_extractor: Feature type ('sift', 'orb', 'superpoint')
            matcher_type: Matcher type ('flann', 'brute_force')
            max_features: Maximum number of features to extract
            ratio_threshold: Lowe's ratio test threshold
            camera_params: Custom camera calibration parameters
            focal_length_factor: Factor for generic focal length estimation
            grayscale: Convert images to grayscale
            target_size: Optional (width, height) to resize images
            **kwargs: Additional parameters for components
        """
        # Initialize components
        self.image_loader = ImageLoader(
            target_size=target_size,
            grayscale=grayscale
        )
        
        self.feature_extractor = FeatureExtractor(
            feature_type=feature_extractor,
            max_features=max_features,
            **kwargs.get('feature_extractor_params', {})
        )
        
        self.feature_matcher = FeatureMatcher(
            matcher_type=matcher_type,
            ratio_threshold=ratio_threshold,
            **kwargs.get('feature_matcher_params', {})
        )
        
        # Camera calibration (will be updated based on image size if generic)
        self.camera_calibration = create_calibration(
            camera_params=camera_params,
            focal_length_factor=focal_length_factor
        )
        
        self.motion_estimator = MotionEstimator(
            calibration=self.camera_calibration,
            **kwargs.get('motion_estimator_params', {})
        )
        
        # Configuration
        self.feature_extractor_type = feature_extractor
        self.matcher_type = matcher_type
        self.grayscale = grayscale
        
        logger.info(
            f"Initialized MotionEstimationPipeline with "
            f"{feature_extractor.upper()} features and {matcher_type.upper()} matcher"
        )
    
    def estimate_motion(
        self,
        source1: Union[str, Path, np.ndarray],
        source2: Union[str, Path, np.ndarray],
        visualize: bool = False
    ) -> Dict[str, Any]:
        """
        Estimate 6 DoF motion between two images.
        
        Args:
            source1: First image (file path or array)
            source2: Second image (file path or array)
            visualize: Whether to include visualization data
            
        Returns:
            Dictionary containing:
            - translation: 3D translation vector [X, Y, Z]
            - rotation: Euler angles [roll, pitch, yaw] in radians
            - rotation_matrix: 3x3 rotation matrix
            - num_inliers: Number of inliers
            - success: Whether estimation succeeded
            - confidence: Confidence score (if computed)
            - image1, image2: Original images (if visualize=True)
            - keypoints1, keypoints2: Keypoints (if visualize=True)
            - matches: Feature matches (if visualize=True)
            
        Raises:
            Exception: If any pipeline stage fails
        """
        logger.info("=" * 60)
        logger.info("Starting 6 DoF motion estimation pipeline")
        logger.info("=" * 60)
        
        try:
            # Stage 1: Load images
            logger.info("Stage 1: Loading images...")
            image1, image2 = self.image_loader.load_pair(source1, source2)
            
            # Update camera calibration based on image size if generic
            if self.camera_calibration.is_generic() or self.camera_calibration.fx is None:
                h, w = image1.shape[:2]
                self.camera_calibration.update_from_image_size(w, h)
            
            logger.info(f"Images loaded: {image1.shape}, {image2.shape}")
            
            # Stage 2: Extract features
            logger.info("Stage 2: Extracting features...")
            kp1, desc1, kp2, desc2 = self.feature_extractor.extract_from_pair(
                image1, image2
            )
            
            if len(kp1) == 0 or len(kp2) == 0:
                raise ValueError("No features detected in one or both images")
            
            logger.info(
                f"Features extracted: Image 1: {len(kp1)}, Image 2: {len(kp2)}"
            )
            
            # Stage 3: Match features
            logger.info("Stage 3: Matching features...")
            matches, points1, points2 = self.feature_matcher.match(
                desc1, desc2, kp1, kp2
            )
            
            logger.info(
                f"Feature matching: {len(matches)} matches found "
                f"(from {len(kp1)} and {len(kp2)} features)"
            )
            
            if len(matches) < 8:
                raise ValueError(
                    f"Insufficient matches ({len(matches)} < 8) for motion estimation.\n"
                    f"  Features in image 1: {len(kp1)}\n"
                    f"  Features in image 2: {len(kp2)}\n"
                    f"  Suggestions:\n"
                    f"    - Images may be too different (not enough overlap)\n"
                    f"    - Try increasing max_features (currently {self.feature_extractor.max_features})\n"
                    f"    - Try different feature extractor (SIFT vs ORB)\n"
                    f"    - Check image quality and ensure sufficient texture"
                )
            
            # Stage 4: Estimate motion
            logger.info("Stage 4: Estimating 6 DoF motion...")
            K = self.camera_calibration.get_intrinsic_matrix()
            motion_result = self.motion_estimator.estimate_with_uncertainty(
                points1, points2, K
            )
            
            if not motion_result['success']:
                logger.error("Motion estimation failed")
                return motion_result
            
            # Add pipeline metadata
            motion_result['pipeline_info'] = {
                'feature_extractor': self.feature_extractor_type,
                'matcher_type': self.matcher_type,
                'num_features_img1': len(kp1),
                'num_features_img2': len(kp2),
                'num_matches': len(matches),
                'camera_calibration': self.camera_calibration.get_parameters()
            }
            
            # Add visualization data if requested
            if visualize:
                motion_result['image1'] = image1
                motion_result['image2'] = image2
                motion_result['keypoints1'] = kp1
                motion_result['keypoints2'] = kp2
                motion_result['matches'] = matches
                motion_result['points1'] = points1
                motion_result['points2'] = points2
            
            logger.info("=" * 60)
            logger.info("Pipeline completed successfully!")
            logger.info("=" * 60)
            
            return motion_result
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            raise
    
    def process_image_sequence(
        self,
        image_sources: List[Union[str, Path, np.ndarray]],
        visualize: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Process a sequence of images to estimate motion between consecutive frames.
        
        Args:
            image_sources: List of image sources
            visualize: Whether to include visualization data
            
        Returns:
            List of motion estimation results for each consecutive pair
        """
        if len(image_sources) < 2:
            raise ValueError("Need at least 2 images for motion estimation")
        
        logger.info(
            f"Processing image sequence with {len(image_sources)} frames"
        )
        
        results = []
        for i in range(len(image_sources) - 1):
            logger.info(f"\nProcessing pair {i+1}/{len(image_sources)-1}")
            
            result = self.estimate_motion(
                image_sources[i],
                image_sources[i + 1],
                visualize=visualize
            )
            
            result['frame_index'] = i
            results.append(result)
        
        logger.info(f"\nProcessed {len(results)} image pairs")
        return results
    
    def process_video(
        self,
        video_path: Union[str, Path],
        frame_skip: int = 1,
        max_frames: Optional[int] = None,
        visualize: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Process video file to estimate motion between frames.
        
        Args:
            video_path: Path to video file
            frame_skip: Number of frames to skip between processing (1 = every frame)
            max_frames: Maximum number of frames to process
            visualize: Whether to include visualization data
            
        Returns:
            List of motion estimation results
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        logger.info(f"Processing video: {video_path}")
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        logger.info(
            f"Video info: {total_frames} frames, {fps:.2f} fps"
        )
        
        results = []
        prev_frame = None
        frame_count = 0
        processed_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Skip frames if requested
                if (frame_count - 1) % (frame_skip + 1) != 0:
                    continue
                
                # Convert BGR to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                if prev_frame is not None:
                    # frame_count is 1-based, convert to 0-based for frame indices
                    current_frame_idx = frame_count - 1
                    prev_frame_idx = current_frame_idx - (frame_skip + 1)
                    
                    logger.info(
                        f"\nProcessing frame pair: {prev_frame_idx} -> {current_frame_idx}"
                    )
                    
                    result = self.estimate_motion(
                        prev_frame,
                        frame,
                        visualize=visualize
                    )
                    
                    # Store 0-based frame index of the current (target) frame
                    result['frame_index'] = current_frame_idx
                    result['prev_frame_index'] = prev_frame_idx
                    results.append(result)
                    
                    processed_count += 1
                    
                    if max_frames and processed_count >= max_frames:
                        logger.info(f"Reached max frames limit: {max_frames}")
                        break
                
                prev_frame = frame
                
        finally:
            cap.release()
        
        logger.info(f"\nProcessed {len(results)} frame pairs from video")
        return results
    
    def process_video_keyframes(
        self,
        video_path: Union[str, Path],
        frame_skip: int = 1,
        max_frames: Optional[int] = None,
        min_inliers: int = 15,
        motion_threshold: float = 30.0
    ) -> List[Dict[str, Any]]:
        """
        Process video using keyframe-based tracking for improved stability.
        
        Instead of tracking frame-to-frame (which accumulates drift), this method
        tracks each frame against a stable "keyframe". The keyframe is only updated
        when tracking quality degrades (too few inliers or too much motion).
        
        This approach significantly reduces drift and jitter, especially for
        handheld footage in small indoor environments.
        
        Args:
            video_path: Path to video file
            frame_skip: Number of frames to skip between processing (1 = every frame)
            max_frames: Maximum number of frames to process
            min_inliers: Minimum number of inliers required. If below this,
                        switch to a new keyframe. Default 15 for handheld footage.
            motion_threshold: Maximum average pixel displacement (in pixels).
                             If exceeded, switch to a new keyframe. Default 30.0.
        
        Returns:
            List of motion estimation results. Each result contains:
            - All standard motion estimation fields (R, t, inliers, etc.)
            - 'keyframe_index': Index of the keyframe this pose is relative to
            - 'keyframe_switched': True if keyframe was switched after this frame
            - 'avg_pixel_displacement': Average feature displacement in pixels
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        logger.info(f"Processing video with keyframe tracking: {video_path}")
        logger.info(f"Keyframe params: min_inliers={min_inliers}, motion_threshold={motion_threshold}px")
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        logger.info(f"Video info: {total_frames} frames, {fps:.2f} fps")
        
        results = []
        
        # Keyframe state
        keyframe_img = None
        keyframe_kp = None
        keyframe_desc = None
        keyframe_index = 0  # Frame index of current keyframe
        
        # Previous frame state (for keyframe switching)
        prev_frame = None
        prev_kp = None
        prev_desc = None
        prev_frame_index = 0
        
        frame_count = 0
        processed_count = 0
        keyframe_switches = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Skip frames if requested
                if (frame_count - 1) % (frame_skip + 1) != 0:
                    continue
                
                # Convert BGR to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                current_frame_index = frame_count - 1  # 0-based
                
                # Initialize keyframe with first frame
                if keyframe_img is None:
                    # Update camera calibration based on image size if needed
                    if self.camera_calibration.is_generic() or self.camera_calibration.fx is None:
                        h, w = frame.shape[:2]
                        self.camera_calibration.update_from_image_size(w, h)
                    
                    # Extract features for keyframe
                    keyframe_kp, keyframe_desc = self.feature_extractor.extract(frame)
                    keyframe_img = frame.copy()
                    keyframe_index = current_frame_index
                    
                    # Also store as previous frame
                    prev_frame = frame.copy()
                    prev_kp = keyframe_kp
                    prev_desc = keyframe_desc
                    prev_frame_index = current_frame_index
                    
                    logger.info(f"Initialized keyframe at frame {keyframe_index} with {len(keyframe_kp)} features")
                    continue
                
                # Extract features for current frame
                curr_kp, curr_desc = self.feature_extractor.extract(frame)
                
                if len(curr_kp) == 0:
                    logger.warning(f"No features detected in frame {current_frame_index}")
                    prev_frame = frame.copy()
                    prev_kp = curr_kp
                    prev_desc = curr_desc
                    prev_frame_index = current_frame_index
                    continue
                
                # Match features against KEYFRAME (not previous frame)
                matches, points_kf, points_curr = self.feature_matcher.match(
                    keyframe_desc, curr_desc, keyframe_kp, curr_kp
                )
                
                # Calculate average pixel displacement
                avg_pixel_displacement = 0.0
                if len(points_kf) > 0 and len(points_curr) > 0:
                    displacements = np.linalg.norm(points_curr - points_kf, axis=1)
                    avg_pixel_displacement = np.mean(displacements)
                
                # Check keyframe switching criteria
                need_keyframe_switch = False
                switch_reason = ""
                
                if len(matches) < min_inliers:
                    need_keyframe_switch = True
                    switch_reason = f"insufficient matches ({len(matches)} < {min_inliers})"
                elif avg_pixel_displacement > motion_threshold:
                    need_keyframe_switch = True
                    switch_reason = f"high motion ({avg_pixel_displacement:.1f}px > {motion_threshold}px)"
                
                # If we need to switch keyframe, use PREVIOUS frame as new keyframe
                if need_keyframe_switch and prev_frame is not None:
                    logger.info(
                        f"Switching keyframe at frame {current_frame_index}: {switch_reason}"
                    )
                    
                    # Set previous frame as new keyframe
                    keyframe_img = prev_frame.copy()
                    keyframe_kp = prev_kp
                    keyframe_desc = prev_desc
                    keyframe_index = prev_frame_index
                    keyframe_switches += 1
                    
                    logger.info(f"New keyframe at frame {keyframe_index} with {len(keyframe_kp)} features")
                    
                    # Re-match against new keyframe
                    matches, points_kf, points_curr = self.feature_matcher.match(
                        keyframe_desc, curr_desc, keyframe_kp, curr_kp
                    )
                    
                    # Recalculate displacement
                    if len(points_kf) > 0 and len(points_curr) > 0:
                        displacements = np.linalg.norm(points_curr - points_kf, axis=1)
                        avg_pixel_displacement = np.mean(displacements)
                
                # Estimate motion relative to keyframe
                result = {
                    'frame_index': current_frame_index,
                    'keyframe_index': keyframe_index,
                    'keyframe_switched': need_keyframe_switch,
                    'avg_pixel_displacement': avg_pixel_displacement,
                    'num_matches': len(matches),
                    'success': False
                }
                
                if len(matches) >= 8:
                    # Estimate pose relative to keyframe
                    K = self.camera_calibration.get_intrinsic_matrix()
                    motion_result = self.motion_estimator.estimate_with_uncertainty(
                        points_kf, points_curr, K
                    )
                    
                    # Merge motion result into our result dict
                    result.update(motion_result)
                    result['keyframe_index'] = keyframe_index
                    result['keyframe_switched'] = need_keyframe_switch
                    result['avg_pixel_displacement'] = avg_pixel_displacement
                else:
                    logger.warning(
                        f"Frame {current_frame_index}: insufficient matches "
                        f"({len(matches)} < 8) for pose estimation"
                    )
                    result['num_inliers'] = len(matches)
                    result['num_pose_inliers'] = 0
                    result['confidence'] = 0.0
                
                results.append(result)
                processed_count += 1
                
                # Store current frame as previous for potential keyframe switching
                prev_frame = frame.copy()
                prev_kp = curr_kp
                prev_desc = curr_desc
                prev_frame_index = current_frame_index
                
                if max_frames and processed_count >= max_frames:
                    logger.info(f"Reached max frames limit: {max_frames}")
                    break
                    
        finally:
            cap.release()
        
        logger.info(f"Processed {len(results)} frames with keyframe tracking")
        logger.info(f"Total keyframe switches: {keyframe_switches}")
        
        return results

    def update_camera_calibration(
        self,
        camera_params: Optional[Dict[str, float]] = None,
        image_width: Optional[int] = None,
        image_height: Optional[int] = None
    ):
        """
        Update camera calibration parameters.
        
        Args:
            camera_params: Custom calibration parameters
            image_width: Image width (for generic calibration)
            image_height: Image height (for generic calibration)
        """
        if camera_params:
            self.camera_calibration.set_parameters(
                fx=camera_params['fx'],
                fy=camera_params['fy'],
                cx=camera_params['cx'],
                cy=camera_params['cy']
            )
        elif image_width and image_height:
            self.camera_calibration.update_from_image_size(
                image_width, image_height
            )
        
        logger.info(f"Updated camera calibration: {self.camera_calibration}")
    
    def __repr__(self) -> str:
        """String representation of pipeline configuration."""
        return (
            f"MotionEstimationPipeline(\n"
            f"  feature_extractor={self.feature_extractor_type},\n"
            f"  matcher={self.matcher_type},\n"
            f"  camera_calibration={self.camera_calibration}\n"
            f")"
        )

