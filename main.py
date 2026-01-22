#!/usr/bin/env python3
"""
CLI entrypoint for MotionEstimationPipeline.

Usage:
    # Two-image mode (outputs R and t to stdout)
    python main.py --img1 <path> --img2 <path> [--K <path>] [--out <path>] [--robotics_axes]
    
    # Video mode (outputs trajectory to CSV and plot)
    python main.py --video <path> [--K <path>] [--step N] [--max_frames M] 
                   [--plot_out path.png] [--csv_out path.csv] [--robotics_axes]
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import logging

from src.pipeline import MotionEstimationPipeline
from src.utils.logger import get_logger

# Configure logging to stderr (not stdout) for CLI
logger = get_logger("motion_estimation_cli")
logger.setLevel(logging.INFO)
# Remove existing handlers
logger.handlers.clear()
# Add stderr handler
stderr_handler = logging.StreamHandler(sys.stderr)
stderr_handler.setFormatter(
    logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
)
logger.addHandler(stderr_handler)


def load_intrinsic_matrix(k_path: str) -> np.ndarray:
    """
    Load a 3x3 intrinsic matrix from file.
    
    Supports:
    - .npy files (numpy load)
    - .txt/.csv files with 3 rows of 3 numbers
    
    Args:
        k_path: Path to the K matrix file
        
    Returns:
        3x3 numpy array
        
    Raises:
        ValueError: If file format is unsupported or matrix is invalid
        FileNotFoundError: If file doesn't exist
    """
    k_path = Path(k_path)
    
    if not k_path.exists():
        raise FileNotFoundError(f"K matrix file not found: {k_path}")
    
    if k_path.suffix == '.npy':
        # Load from .npy file
        K = np.load(k_path)
    elif k_path.suffix in ['.txt', '.csv']:
        # Load from text file (3 rows, 3 columns)
        K = np.loadtxt(k_path)
    else:
        raise ValueError(
            f"Unsupported file format: {k_path.suffix}. "
            f"Supported formats: .npy, .txt, .csv"
        )
    
    # Validate shape
    if K.shape != (3, 3):
        raise ValueError(
            f"Invalid K matrix shape: {K.shape}. Expected (3, 3)"
        )
    
    logger.info(f"Loaded K matrix from {k_path}")
    logger.debug(f"K matrix:\n{K}")
    
    return K.astype(np.float64)


def format_output(R: np.ndarray, t: np.ndarray) -> str:
    """
    Format rotation matrix and translation vector for stdout output.
    
    Args:
        R: 3x3 rotation matrix
        t: 3-element translation vector
        
    Returns:
        Formatted string for stdout
    """
    # Ensure R is 3x3 and t is 3 elements
    R = np.asarray(R).reshape(3, 3)
    t = np.asarray(t).flatten()[:3]
    
    lines = ["R:"]
    for i in range(3):
        lines.append(f"{R[i, 0]:.6f} {R[i, 1]:.6f} {R[i, 2]:.6f}")
    
    lines.append("t:")
    lines.append(f"{t[0]:.6f} {t[1]:.6f} {t[2]:.6f}")
    
    return "\n".join(lines)


def run_two_image_mode(args) -> int:
    """
    Run motion estimation between two images.
    Outputs R and t to stdout (or file if --out specified).
    
    Args:
        args: Parsed command-line arguments
        
    Returns:
        Exit code (0 for success, 1 for failure)
    """
    # Validate image paths
    img1_path = Path(args.img1)
    img2_path = Path(args.img2)
    
    if not img1_path.exists():
        print(f"Error: Image 1 not found: {img1_path}", file=sys.stderr)
        return 1
    
    if not img2_path.exists():
        print(f"Error: Image 2 not found: {img2_path}", file=sys.stderr)
        return 1
    
    try:
        # Initialize pipeline
        pipeline = MotionEstimationPipeline()
        
        # Load and set K matrix if provided
        if args.K is not None:
            try:
                K = load_intrinsic_matrix(args.K)
                camera_params = {
                    'fx': K[0, 0],
                    'fy': K[1, 1],
                    'cx': K[0, 2],
                    'cy': K[1, 2]
                }
                pipeline.update_camera_calibration(camera_params=camera_params)
                logger.info("Using custom camera calibration from K matrix file")
            except Exception as e:
                print(f"Error loading K matrix: {e}", file=sys.stderr)
                return 1
        
        # Run motion estimation
        logger.info(f"Processing images: {img1_path} and {img2_path}")
        result = pipeline.estimate_motion(
            str(img1_path),
            str(img2_path),
            visualize=False
        )
        
        # Check if estimation succeeded
        if not result.get('success', False):
            error_msg = "Motion estimation failed"
            if 'pipeline_info' in result:
                num_matches = result['pipeline_info'].get('num_matches', 0)
                if num_matches < 8:
                    error_msg = f"Motion estimation failed: insufficient matches ({num_matches} < 8)"
            print(error_msg, file=sys.stderr)
            return 1
        
        # Select output convention based on --robotics_axes flag
        if args.robotics_axes:
            R = result['rotation_matrix']
            t = result['translation']
        else:
            R = result.get('rotation_matrix_opencv', result['rotation_matrix'])
            t = result.get('translation_opencv', result['translation'])
        
        # Format and output results
        output_text = format_output(R, t)
        
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, 'w') as f:
                f.write(output_text + '\n')
            logger.info(f"Output saved to {out_path}")
        else:
            print(output_text)
        
        return 0
        
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        logger.exception("Motion estimation failed with exception")
        return 1


def run_video_mode(args) -> int:
    """
    Run motion estimation on a video file.
    Accumulates poses to build camera trajectory.
    Outputs CSV and/or plot file.
    
    Supports two tracking modes:
    - Frame-to-frame (legacy): Tracks consecutive frames, accumulates drift
    - Keyframe-based (default): Tracks against stable keyframes for reduced drift
    
    Args:
        args: Parsed command-line arguments
        
    Returns:
        Exit code (0 for success, 1 for failure)
    """
    from src.trajectory import TrajectoryBuilder, save_trajectory_csv
    from src.utils.trajectory_plot import plot_trajectory_full
    import cv2
    
    video_path = Path(args.video)
    
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}", file=sys.stderr)
        return 1
    
    # Check that at least one output is specified
    if not args.csv_out and not args.plot_out:
        logger.warning("No output specified (--csv_out or --plot_out). "
                      "Results will only be logged.")
    
    try:
        # Get video info first
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Error: Failed to open video: {video_path}", file=sys.stderr)
            return 1
        
        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        
        logger.info(f"Video: {video_path}")
        logger.info(f"Total frames: {total_video_frames}, FPS: {fps:.2f}")
        
        # Initialize pipeline
        pipeline = MotionEstimationPipeline()
        
        # Load and set K matrix if provided
        if args.K is not None:
            try:
                K = load_intrinsic_matrix(args.K)
                camera_params = {
                    'fx': K[0, 0],
                    'fy': K[1, 1],
                    'cx': K[0, 2],
                    'cy': K[1, 2]
                }
                pipeline.update_camera_calibration(camera_params=camera_params)
                logger.info("Using custom camera calibration from K matrix file")
            except Exception as e:
                print(f"Error loading K matrix: {e}", file=sys.stderr)
                return 1
        
        # Process video - get pairwise motion estimates
        # Note: frame_skip in pipeline means "skip N frames between pairs"
        # Our --step N means "process every Nth frame"
        # So: step=1 -> every frame -> frame_skip=0
        #     step=2 -> every 2nd frame -> frame_skip=1
        frame_skip = max(0, args.step - 1)
        
        logger.info(f"Processing video with step={args.step} (frame_skip={frame_skip})")
        if args.max_frames:
            logger.info(f"Max frames limit: {args.max_frames}")
        
        # Choose tracking mode: keyframe-based (default) or frame-to-frame (legacy)
        use_keyframes = not args.no_keyframes
        
        if use_keyframes:
            # =====================================================================
            # KEYFRAME-BASED TRACKING (New - reduces drift and jitter)
            # =====================================================================
            logger.info("Using KEYFRAME-BASED tracking mode")
            logger.info(f"Keyframe params: min_inliers={args.min_inliers}, "
                       f"motion_threshold={args.motion_threshold}px")
            
            results = pipeline.process_video_keyframes(
                str(video_path),
                frame_skip=frame_skip,
                max_frames=args.max_frames,
                min_inliers=args.min_inliers,
                motion_threshold=args.motion_threshold
            )
            
            if not results:
                print("Error: No frames were processed", file=sys.stderr)
                return 1
            
            logger.info(f"Processed {len(results)} frames with keyframe tracking")
            
            # Build trajectory using keyframe-relative poses
            trajectory = TrajectoryBuilder(step_size=1.0)
            
            # Keyframe origin tracking:
            # current_keyframe_origin is the world pose of the current keyframe
            # When keyframe changes, we update it to the last known camera pose
            current_keyframe_origin = np.eye(4, dtype=np.float64)
            last_keyframe_index = None
            last_valid_pose = np.eye(4, dtype=np.float64)
            keyframe_switch_count = 0
            
            for result in results:
                frame_idx = result.get('frame_index', 0)
                success = result.get('success', False)
                num_inliers = result.get('num_inliers', 0)
                num_pose_inliers = result.get('num_pose_inliers', 0)
                confidence = result.get('confidence', 0.0)
                keyframe_idx = result.get('keyframe_index', 0)
                keyframe_switched = result.get('keyframe_switched', False)
                
                # Detect keyframe change
                if last_keyframe_index is not None and keyframe_idx != last_keyframe_index:
                    # Keyframe has changed!
                    # Update keyframe origin to be the last known camera pose
                    current_keyframe_origin = last_valid_pose.copy()
                    keyframe_switch_count += 1
                    logger.debug(
                        f"Keyframe switch #{keyframe_switch_count} at frame {frame_idx}: "
                        f"origin updated to previous pose"
                    )
                
                last_keyframe_index = keyframe_idx
                
                if success:
                    # Select coordinate convention based on --robotics_axes flag
                    if args.robotics_axes:
                        R_rel = result.get('rotation_matrix', np.eye(3))
                        t_rel = result.get('translation', np.zeros(3))
                    else:
                        R_rel = result.get('rotation_matrix_opencv', 
                                          result.get('rotation_matrix', np.eye(3)))
                        t_rel = result.get('translation_opencv', 
                                          result.get('translation', np.zeros(3)))
                    
                    # Normalize and scale translation (consistent with TrajectoryBuilder)
                    t_rel = np.asarray(t_rel).flatten()
                    t_norm = np.linalg.norm(t_rel)
                    if t_norm > 1e-10:
                        t_rel = t_rel / t_norm * trajectory.step_size
                    else:
                        t_rel = np.zeros(3)
                    
                    # Build relative transform T_keyframe_to_current
                    # This transforms points from keyframe frame to current camera frame
                    T_rel = TrajectoryBuilder.build_transform_4x4(R_rel, t_rel)
                    
                    # Compute global pose:
                    # T_world_curr = current_keyframe_origin @ inv(T_rel)
                    # 
                    # Explanation:
                    # - T_rel transforms points FROM keyframe TO current camera
                    # - inv(T_rel) transforms points FROM current camera TO keyframe
                    # - current_keyframe_origin transforms points FROM keyframe TO world
                    # - So: T_world_curr = current_keyframe_origin @ inv(T_rel)
                    #   transforms points FROM current camera TO world
                    T_rel_inv = np.linalg.inv(T_rel)
                    T_world_curr = current_keyframe_origin @ T_rel_inv
                    
                    # Set the world pose directly
                    trajectory.set_world_pose(T_world_curr)
                    
                    # Store for next keyframe switch
                    last_valid_pose = T_world_curr.copy()
                else:
                    # Pose estimation failed - keep previous pose
                    trajectory.set_world_pose(last_valid_pose)
                
                # Add trajectory point at current world pose
                trajectory.add_trajectory_point(
                    frame_index=frame_idx,
                    success=success,
                    num_inliers=num_inliers,
                    num_pose_inliers=num_pose_inliers,
                    confidence=confidence
                )
            
            logger.info(f"Total keyframe switches during trajectory building: {keyframe_switch_count}")
            
        else:
            # =====================================================================
            # FRAME-TO-FRAME TRACKING (Legacy - accumulates drift)
            # =====================================================================
            logger.info("Using FRAME-TO-FRAME tracking mode (legacy)")
            
            results = pipeline.process_video(
                str(video_path),
                frame_skip=frame_skip,
                max_frames=args.max_frames,
                visualize=False
            )
            
            if not results:
                print("Error: No frame pairs were processed", file=sys.stderr)
                return 1
            
            logger.info(f"Processed {len(results)} frame pairs")
            
            # Build trajectory by accumulating poses (original logic)
            trajectory = TrajectoryBuilder(step_size=1.0)
            
            for result in results:
                frame_idx = result.get('frame_index', 0)
                success = result.get('success', False)
                num_inliers = result.get('num_inliers', 0)
                num_pose_inliers = result.get('num_pose_inliers', 0)
                confidence = result.get('confidence', 0.0)
                
                # Select coordinate convention based on --robotics_axes flag
                if args.robotics_axes:
                    R = result.get('rotation_matrix', np.eye(3))
                    t = result.get('translation', np.zeros(3))
                else:
                    R = result.get('rotation_matrix_opencv', 
                                  result.get('rotation_matrix', np.eye(3)))
                    t = result.get('translation_opencv', 
                                  result.get('translation', np.zeros(3)))
                
                # Add to trajectory
                trajectory.add_relative_pose(
                    R=R,
                    t=t,
                    frame_index=frame_idx,
                    success=success,
                    num_inliers=num_inliers,
                    num_pose_inliers=num_pose_inliers,
                    confidence=confidence
                )
        
        # Apply post-processing if requested
        if args.remove_outliers > 0:
            outliers_removed = trajectory.remove_outliers(threshold_std=args.remove_outliers)
            logger.info(f"Removed {outliers_removed} outlier jumps")
        
        if args.smooth > 0:
            trajectory.smooth_trajectory(window_size=args.smooth)
            logger.info(f"Applied smoothing with window_size={args.smooth}")
        
        # Get statistics
        stats = trajectory.get_statistics()
        
        # Print summary to stderr
        print("\n" + "=" * 50, file=sys.stderr)
        print("=== Video Trajectory Summary ===", file=sys.stderr)
        print("=" * 50, file=sys.stderr)
        tracking_mode = "Keyframe-based" if use_keyframes else "Frame-to-frame"
        print(f"Tracking mode: {tracking_mode}", file=sys.stderr)
        print(f"Total frames in video: {total_video_frames}", file=sys.stderr)
        print(f"Frame pairs attempted: {stats['total_pairs_attempted']}", file=sys.stderr)
        print(f"Successful poses: {stats['successful_poses']}", file=sys.stderr)
        print(f"Skipped poses: {stats['skipped_poses']}", file=sys.stderr)
        print(f"Success rate: {stats['success_rate']:.1f}%", file=sys.stderr)
        print(f"Average num_inliers: {stats['average_inliers']:.1f}", file=sys.stderr)
        print(f"Average confidence: {stats['average_confidence']:.3f}", file=sys.stderr)
        print(f"Trajectory points: {stats['num_trajectory_points']}", file=sys.stderr)
        print("=" * 50 + "\n", file=sys.stderr)
        
        # Save CSV if requested
        if args.csv_out:
            trajectory_data = trajectory.get_trajectory_data()
            save_trajectory_csv(trajectory_data, args.csv_out)
            logger.info(f"Saved trajectory CSV to {args.csv_out}")
        
        # Save plot if requested
        if args.plot_out:
            trajectory_data = trajectory.get_trajectory_data()
            
            if len(trajectory_data) < 2:
                logger.warning("Not enough trajectory points to plot")
            else:
                convention_str = "Robotics" if args.robotics_axes else "OpenCV"
                # Use full plot with 2D, 3D trajectory and X,Y,Z time series
                plot_trajectory_full(
                    trajectory_data=trajectory_data,
                    robotics_axes=args.robotics_axes,
                    title=f"Camera Trajectory ({convention_str} Convention)",
                    save_path=args.plot_out,
                    show=False
                )
                logger.info(f"Saved trajectory plot to {args.plot_out}")
        
        return 0
        
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        logger.exception("Video processing failed with exception")
        return 1


def main():
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Estimate 6 DoF camera motion from images or video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Two-image mode with default calibration
  python main.py --img1 image1.jpg --img2 image2.jpg
  
  # Two-image mode with custom K matrix
  python main.py --img1 image1.jpg --img2 image2.jpg --K camera_matrix.npy
  
  # Two-image mode with robotics convention output
  python main.py --img1 image1.jpg --img2 image2.jpg --robotics_axes
  
  # Video mode - keyframe tracking (default, reduced drift)
  python main.py --video video.mp4 --csv_out trajectory.csv --plot_out trajectory.png
  
  # Video mode - keyframe tracking with custom thresholds for handheld footage
  python main.py --video video.mp4 --min_inliers 15 --motion_threshold 30 --csv_out traj.csv
  
  # Video mode - legacy frame-to-frame tracking (more drift)
  python main.py --video video.mp4 --no_keyframes --csv_out trajectory.csv
  
  # Video mode - process every 5th frame with max 100 frames
  python main.py --video video.mp4 --step 5 --max_frames 100 --csv_out traj.csv
  
  # Video mode with custom K matrix and robotics convention
  python main.py --video video.mp4 --K camera.npy --robotics_axes --plot_out traj.png
        """
    )
    
    # Create mutually exclusive group for input mode
    input_group = parser.add_mutually_exclusive_group(required=True)
    
    input_group.add_argument(
        '--img1',
        type=str,
        help='Path to first image (two-image mode)'
    )
    
    input_group.add_argument(
        '--video',
        type=str,
        help='Path to video file (video mode)'
    )
    
    # Two-image mode argument (must be provided with --img1)
    parser.add_argument(
        '--img2',
        type=str,
        help='Path to second image (required for two-image mode)'
    )
    
    # Common arguments
    parser.add_argument(
        '--K',
        type=str,
        default=None,
        help='Path to camera intrinsic matrix file (.npy, .txt, or .csv)'
    )
    
    parser.add_argument(
        '--robotics_axes',
        action='store_true',
        help='Use robotics convention (X-forward, Y-left, Z-up). '
             'If not set, uses OpenCV convention (X-right, Y-down, Z-forward)'
    )
    
    # Two-image mode output
    parser.add_argument(
        '--out',
        type=str,
        default=None,
        help='Path to save R/t output (two-image mode only)'
    )
    
    # Video mode arguments
    parser.add_argument(
        '--step',
        type=int,
        default=1,
        help='Process every Nth frame (video mode, default: 1 = every frame)'
    )
    
    parser.add_argument(
        '--max_frames',
        type=int,
        default=None,
        help='Maximum number of frame pairs to process (video mode)'
    )
    
    parser.add_argument(
        '--csv_out',
        type=str,
        default=None,
        help='Path to save trajectory CSV (video mode)'
    )
    
    parser.add_argument(
        '--plot_out',
        type=str,
        default=None,
        help='Path to save trajectory plot PNG (video mode)'
    )
    
    # Post-processing options (video mode)
    parser.add_argument(
        '--smooth',
        type=int,
        default=0,
        metavar='N',
        help='Apply moving average smoothing with window size N (video mode). '
             'Try: 3 (light), 5 (medium), 7 (heavy). 0 = disabled (default)'
    )
    
    parser.add_argument(
        '--remove_outliers',
        type=float,
        default=0.0,
        metavar='STD',
        help='Remove trajectory outliers exceeding STD standard deviations (video mode). '
             'Try: 2.0 (aggressive), 2.5 (medium), 3.0 (conservative). 0 = disabled (default)'
    )
    
    # Keyframe tracking options (video mode)
    parser.add_argument(
        '--no_keyframes',
        action='store_true',
        help='Disable keyframe-based tracking and use legacy frame-to-frame tracking. '
             'Keyframe tracking is enabled by default for reduced drift.'
    )
    
    parser.add_argument(
        '--min_inliers',
        type=int,
        default=15,
        metavar='N',
        help='Minimum inliers required before switching keyframe (video mode, keyframe tracking). '
             'Lower values = more stable but may accumulate drift. Default: 15 (good for handheld)'
    )
    
    parser.add_argument(
        '--motion_threshold',
        type=float,
        default=30.0,
        metavar='PX',
        help='Maximum average pixel displacement before switching keyframe (video mode). '
             'Lower values = switch keyframes more often. Default: 30.0 pixels (good for handheld)'
    )
    
    args = parser.parse_args()
    
    # Validate arguments based on mode
    if args.img1:
        # Two-image mode
        if not args.img2:
            parser.error("--img2 is required when using --img1 (two-image mode)")
        return run_two_image_mode(args)
    else:
        # Video mode
        if args.img2:
            parser.error("--img2 cannot be used with --video (video mode)")
        if args.out:
            parser.error("--out cannot be used with --video. Use --csv_out or --plot_out instead")
        if args.step < 1:
            parser.error("--step must be at least 1")
        return run_video_mode(args)


if __name__ == "__main__":
    sys.exit(main())
