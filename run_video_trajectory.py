#!/usr/bin/env python3
"""
Improved video trajectory estimation script.

This script uses the new VideoTrajectoryEstimator to produce smooth,
interpretable translation trajectories from monocular video.

Usage:
    python run_video_trajectory.py --video path/to/video.mp4 --plot_out trajectory.png
"""

import sys
import argparse
from pathlib import Path
from typing import Optional
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.video_trajectory_estimator import VideoTrajectoryEstimator
from src.utils.trajectory_plot import (
    plot_trajectory_full,
    plot_movement_directions,
    plot_keyframe_movements
)
from src.trajectory import save_trajectory_csv
from src.core.camera_calibration import create_calibration


def load_camera_calibration(calib_path: Optional[str] = None) -> Optional[object]:
    """Load camera calibration from file if provided."""
    if calib_path is None:
        return None
    
    calib_path = Path(calib_path)
    if not calib_path.exists():
        print(f"Warning: Calibration file not found: {calib_path}")
        return None
    
    try:
        # Read K matrix from file (3x3 matrix)
        K = np.loadtxt(calib_path)
        if K.shape != (3, 3):
            print(f"Warning: Invalid calibration matrix shape: {K.shape}")
            return None
        
        # Extract parameters
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        
        calibration = create_calibration(camera_params={
            'fx': fx,
            'fy': fy,
            'cx': cx,
            'cy': cy
        })
        
        print(f"Loaded camera calibration from {calib_path}")
        return calibration
    except Exception as e:
        print(f"Warning: Failed to load calibration: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Improved video trajectory estimation with smooth translation tracking",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script processes monocular video to estimate smooth camera translation trajectories.
It focuses on translation motion while de-emphasizing small rotations (hand shake).

Key features:
- Optical flow-based feature tracking (robust to motion blur)
- Intelligent keyframe selection
- Temporal smoothing for clean output
- Translation-focused (rotation de-emphasized)

Example:
    python run_video_trajectory.py --video video.mp4 --plot_out trajectory.png --smoothing 7
        """
    )
    
    parser.add_argument('--video', type=str, required=True, help='Path to video file')
    parser.add_argument('--calibration', type=str, default=None,
                       help='Path to camera calibration file (3x3 K matrix)')
    parser.add_argument('--min_inliers', type=int, default=20,
                       help='Minimum inliers for valid pose (default: 20)')
    parser.add_argument('--keyframe_threshold', type=float, default=30.0,
                       help='Pixel motion threshold for keyframe switch (default: 30.0)')
    parser.add_argument('--keyframe_min_frames', type=int, default=10,
                       help='Minimum frames between keyframe switches (default: 10)')
    parser.add_argument('--smoothing', type=int, default=7,
                       help='Smoothing window size (odd number, default: 7)')
    parser.add_argument('--scale_method', type=str, default='flow_magnitude',
                       choices=['flow_magnitude', 'fixed', 'adaptive'],
                       help='Scale estimation method (default: flow_magnitude)')
    parser.add_argument('--fixed_step', type=float, default=1.0,
                       help='Fixed step size when scale_method=fixed (default: 1.0)')
    parser.add_argument('--rotation_weight', type=float, default=0.3,
                       help='Rotation weight for world frame (0-1, lower=less rotation, default: 0.3)')
    parser.add_argument('--dominant_direction', type=float, default=0.6,
                       help='Dominant direction threshold (0-1). If one axis > this %% of total, filter others. '
                            'Higher = more aggressive filtering. Set to 0 to disable. (default: 0.6)')
    parser.add_argument('--csv_out', type=str, default=None, help='Path to save CSV')
    parser.add_argument('--plot_out', type=str, default=None, help='Path to save plot')
    parser.add_argument('--visualize', action='store_true', help='Show tracking video')
    parser.add_argument('--max_frames', type=int, default=None, help='Max frames to process')
    parser.add_argument('--continuous-plot', action='store_true',
                       help='Use continuous line plot instead of keyframe segments')
    parser.add_argument('--hide-all-points', action='store_true',
                       help='Hide intermediate points, show only keyframe segments')
    parser.add_argument('--direction-plot', type=str, default=None,
                       help='Path to save movement direction plot (Forward/Back, Left/Right, Up/Down per frame)')
    parser.add_argument('--keyframe-plot', type=str, default=None,
                       help='Path to save keyframe movement plot (movement between keyframes only)')
    
    args = parser.parse_args()
    
    # Validate video path
    if not Path(args.video).exists():
        print(f"Error: Video not found: {args.video}", file=sys.stderr)
        return 1
    
    # Load calibration
    calibration = load_camera_calibration(args.calibration)
    
    # Create estimator
    estimator = VideoTrajectoryEstimator(
        calibration=calibration,
        min_inliers=args.min_inliers,
        keyframe_motion_threshold=args.keyframe_threshold,
        keyframe_min_frames=args.keyframe_min_frames,
        smoothing_window=args.smoothing,
        scale_method=args.scale_method,
        fixed_step_size=args.fixed_step,
        rotation_weight=args.rotation_weight,
        dominant_direction_threshold=args.dominant_direction
    )
    
    # Process video
    print(f"\nProcessing video: {args.video}")
    print(f"Settings:")
    print(f"  Min inliers: {args.min_inliers}")
    print(f"  Keyframe threshold: {args.keyframe_threshold}px")
    print(f"  Smoothing window: {args.smoothing}")
    print(f"  Scale method: {args.scale_method}")
    print(f"  Rotation weight: {args.rotation_weight}")
    print(f"  Dominant direction threshold: {args.dominant_direction}")
    print("-" * 50)
    
    motions = estimator.process_video(
        args.video,
        max_frames=args.max_frames,
        visualize=args.visualize
    )
    
    # Get trajectory with smoothing
    trajectory_data = estimator.get_trajectory(apply_smoothing=True)
    stats = estimator.get_statistics()
    
    # Print summary
    print("\n" + "=" * 50)
    print("TRAJECTORY ESTIMATION SUMMARY")
    print("=" * 50)
    print(f"Total frames: {stats['total_frames']}")
    print(f"Successful: {stats['successful_poses']}/{stats['total_pairs_attempted']} "
          f"({stats['success_rate']:.1f}%)")
    print(f"Keyframes: {stats['num_keyframes']}")
    print(f"Average inliers: {stats['average_inliers']:.1f}")
    print(f"Average confidence: {stats['average_confidence']:.4f}")
    print("=" * 50)
    
    # Save CSV
    if args.csv_out:
        save_trajectory_csv(trajectory_data, args.csv_out)
        print(f"\nSaved trajectory CSV to: {args.csv_out}")
    
    # Save/show plot
    if args.plot_out or not args.csv_out:
        # Determine plot mode
        use_keyframe_segments = not args.continuous_plot
        show_all_points = not args.hide_all_points
        
        plot_trajectory_full(
            trajectory_data,
            robotics_axes=False,  # Use OpenCV convention
            title="Improved Camera Translation Trajectory",
            save_path=args.plot_out,
            show=(args.plot_out is None),  # Show if not saving
            keyframe_segments=use_keyframe_segments,
            show_all_points=show_all_points
        )
        if args.plot_out:
            plot_mode = "keyframe segments" if use_keyframe_segments else "continuous"
            print(f"\nSaved trajectory plot to: {args.plot_out} (mode: {plot_mode})")
    
    # Save direction plot (debugging)
    if args.direction_plot:
        plot_movement_directions(
            trajectory_data,
            robotics_axes=False,
            title="Movement Direction Analysis",
            save_path=args.direction_plot,
            show=False
        )
        print(f"Saved direction plot to: {args.direction_plot}")
    
    # Save keyframe movement plot (debugging)
    if args.keyframe_plot:
        plot_keyframe_movements(
            trajectory_data,
            robotics_axes=False,
            title="Movement Between Keyframes",
            save_path=args.keyframe_plot,
            show=False
        )
        print(f"Saved keyframe plot to: {args.keyframe_plot}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
