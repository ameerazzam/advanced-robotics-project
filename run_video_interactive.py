#!/usr/bin/env python3
"""
Interactive Video Trajectory Estimation Script.

This script guides you through setting up optimal parameters for your video
through an interactive console Q&A session.

Usage:
    python run_video_interactive.py --video path/to/video.mp4
    
    # With output files:
    python run_video_interactive.py --video video.mp4 --plot_out trajectory.png --csv_out trajectory.csv
    
    # Quick mode with preset (skip questions):
    python run_video_interactive.py --video video.mp4 --preset indoor_handheld
    
    # List available presets:
    python run_video_interactive.py --list-presets
"""

import sys
import argparse
from pathlib import Path
from typing import Optional

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.interactive_analyzer import (
    InteractiveVideoAnalyzer, 
    PRESETS, 
    quick_analyze
)
from src.video_trajectory_estimator import VideoTrajectoryEstimator
from src.utils.trajectory_plot import (
    plot_trajectory_full, 
    plot_movement_directions,
    plot_keyframe_movements
)
from src.trajectory import save_trajectory_csv
from src.core.camera_calibration import create_calibration
import numpy as np


def load_camera_calibration(calib_path: Optional[str] = None):
    """Load camera calibration from file if provided."""
    if calib_path is None:
        return None
    
    calib_path = Path(calib_path)
    if not calib_path.exists():
        print(f"Warning: Calibration file not found: {calib_path}")
        return None
    
    try:
        K = np.loadtxt(calib_path)
        if K.shape != (3, 3):
            print(f"Warning: Invalid calibration matrix shape: {K.shape}")
            return None
        
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        
        calibration = create_calibration(camera_params={
            'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy
        })
        print(f"Loaded camera calibration from {calib_path}")
        return calibration
    except Exception as e:
        print(f"Warning: Failed to load calibration: {e}")
        return None


def list_presets():
    """List all available presets."""
    print("\n" + "="*60)
    print("AVAILABLE PRESETS")
    print("="*60)
    for name, preset in PRESETS.items():
        print(f"\n  {name}:")
        print(f"    {preset['description']}")
    print("\n" + "="*60)
    print("\nUsage: python run_video_interactive.py --video video.mp4 --preset <preset_name>")
    print("="*60)


def print_banner():
    """Print welcome banner."""
    print("\n" + "="*60)
    print("   INTERACTIVE VIDEO TRAJECTORY ESTIMATOR")
    print("="*60)
    print("This tool will guide you through setting up optimal")
    print("parameters for analyzing camera motion in your video.")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(
        description="Interactive video trajectory estimation with guided parameter tuning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script provides an interactive experience for video trajectory estimation.
It asks questions about your video to automatically tune the estimation parameters.

INTERACTIVE MODE (default):
    python run_video_interactive.py --video video.mp4 --plot_out trajectory.png
    
    The script will:
    1. Analyze your video (resolution, FPS, motion, features)
    2. Ask questions about scene type, depth, camera motion, etc.
    3. Compute optimal parameters based on your answers
    4. Run the trajectory estimation
    5. Save/display results

QUICK MODE (with presets):
    python run_video_interactive.py --video video.mp4 --preset indoor_handheld
    
    Skip questions by using a preset profile.
    
LIST PRESETS:
    python run_video_interactive.py --list-presets

AVAILABLE PRESETS:
    - indoor_handheld    : Indoor scene, hand-held camera
    - indoor_stable      : Indoor scene, stable camera
    - outdoor_walking    : Outdoor scene, walking with camera
    - outdoor_drone      : Aerial drone footage
    - close_inspection   : Close-up inspection of objects
    - panning_shot       : Mostly panning/rotating shot
        """
    )
    
    parser.add_argument('--video', type=str, help='Path to video file')
    parser.add_argument('--calibration', type=str, default=None,
                       help='Path to camera calibration file (3x3 K matrix)')
    parser.add_argument('--preset', type=str, default=None,
                       choices=list(PRESETS.keys()),
                       help='Use a preset profile (skip questions)')
    parser.add_argument('--list-presets', action='store_true',
                       help='List all available presets')
    parser.add_argument('--csv_out', type=str, default=None,
                       help='Path to save CSV')
    parser.add_argument('--plot_out', type=str, default=None,
                       help='Path to save plot')
    parser.add_argument('--visualize', action='store_true',
                       help='Show tracking video during processing')
    parser.add_argument('--max_frames', type=int, default=None,
                       help='Max frames to process')
    parser.add_argument('--quiet', '-q', action='store_true',
                       help='Minimal output (skip interpretation guide)')
    parser.add_argument('--continuous-plot', action='store_true',
                       help='Use continuous line plot instead of keyframe segments (default: keyframe segments)')
    parser.add_argument('--hide-all-points', action='store_true',
                       help='Hide all intermediate points, show only keyframe segments')
    parser.add_argument('--direction-plot', type=str, default=None,
                       help='Path to save movement direction plot (shows Forward/Back, Left/Right, Up/Down per frame)')
    parser.add_argument('--keyframe-plot', type=str, default=None,
                       help='Path to save keyframe movement plot (shows movement between keyframes only)')
    
    args = parser.parse_args()
    
    # Handle list-presets
    if args.list_presets:
        list_presets()
        return 0
    
    # Validate video path
    if not args.video:
        parser.print_help()
        print("\nError: --video is required (unless using --list-presets)")
        return 1
    
    if not Path(args.video).exists():
        print(f"Error: Video not found: {args.video}", file=sys.stderr)
        return 1
    
    # Print banner
    print_banner()
    
    # Create analyzer
    analyzer = InteractiveVideoAnalyzer()
    
    # Run analysis
    if args.preset:
        # Quick mode with preset
        print(f"\nUsing preset: {args.preset}")
        print(f"  {PRESETS[args.preset]['description']}")
        
        analyzer.analyze_video(args.video)
        analyzer.print_video_info()
        
        # Apply preset
        from src.interactive_analyzer import UserAnswers
        p = PRESETS[args.preset]
        analyzer.user_answers = UserAnswers(
            scene_type=p["scene_type"],
            depth_range=p["depth_range"],
            camera_motion=p["camera_motion"],
            motion_pattern=p["motion_pattern"],
            stability=p["stability"],
        )
        
        analyzer.compute_parameters()
        analyzer.print_parameters()
    else:
        # Interactive mode
        result = analyzer.run_interactive_session(args.video)
    
    # Get parameters
    estimator_kwargs = analyzer.get_estimator_kwargs()
    
    # Load calibration
    calibration = load_camera_calibration(args.calibration)
    
    # Create estimator
    estimator = VideoTrajectoryEstimator(
        calibration=calibration,
        **estimator_kwargs
    )
    
    # Confirm before processing
    print("\n" + "-"*60)
    print("Ready to process video with the above parameters.")
    confirm = input("Press Enter to continue (or 'q' to quit): ").strip().lower()
    if confirm == 'q':
        print("Cancelled.")
        return 0
    
    # Process video
    print(f"\nProcessing video: {args.video}")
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
    print("\n" + "="*60)
    print("TRAJECTORY ESTIMATION RESULTS")
    print("="*60)
    print(f"Total frames: {stats['total_frames']}")
    print(f"Successful: {stats['successful_poses']}/{stats['total_pairs_attempted']} "
          f"({stats['success_rate']:.1f}%)")
    print(f"Keyframes: {stats['num_keyframes']}")
    print(f"Average inliers: {stats['average_inliers']:.1f}")
    print(f"Average confidence: {stats['average_confidence']:.4f}")
    
    # Compute trajectory stats
    if len(trajectory_data) > 1:
        xs = [p['x'] for p in trajectory_data]
        ys = [p['y'] for p in trajectory_data]
        zs = [p['z'] for p in trajectory_data]
        
        total_distance = sum(
            np.sqrt((trajectory_data[i]['x'] - trajectory_data[i-1]['x'])**2 +
                   (trajectory_data[i]['y'] - trajectory_data[i-1]['y'])**2 +
                   (trajectory_data[i]['z'] - trajectory_data[i-1]['z'])**2)
            for i in range(1, len(trajectory_data))
        )
        
        print(f"\nTrajectory Statistics:")
        print(f"  Total distance: {total_distance:.2f} units")
        print(f"  X range: [{min(xs):.2f}, {max(xs):.2f}]")
        print(f"  Y range: [{min(ys):.2f}, {max(ys):.2f}]")
        print(f"  Z range: [{min(zs):.2f}, {max(zs):.2f}]")
        
        # Scale interpretation
        if analyzer.parameters and analyzer.parameters.scale_factor != 1.0:
            scale = analyzer.parameters.scale_factor
            print(f"\nReal-world estimate (scale factor: {scale:.2f}):")
            print(f"  Total distance: ~{total_distance * scale:.2f} meters")
    
    print("="*60)
    
    # Print interpretation guide
    if not args.quiet:
        analyzer.print_interpretation_guide()
    
    # Save CSV
    if args.csv_out:
        save_trajectory_csv(trajectory_data, args.csv_out)
        print(f"\nSaved trajectory CSV to: {args.csv_out}")
    
    # Save/show plot
    if args.plot_out or not args.csv_out:
        # Generate title with context
        title = "Camera Trajectory"
        if analyzer.user_answers:
            ua = analyzer.user_answers
            title = f"Camera Trajectory ({ua.scene_type.value}, {ua.camera_motion.value})"
        
        # Determine plot mode
        use_keyframe_segments = not args.continuous_plot
        show_all_points = not args.hide_all_points
        
        plot_trajectory_full(
            trajectory_data,
            robotics_axes=False,
            title=title,
            save_path=args.plot_out,
            show=(args.plot_out is None),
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
            title="Movement Direction Analysis (per frame)",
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
    
    print("\nDone!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
