"""
6DoF Motion Estimation - Unified CLI
====================================

Two modes:
  FLOW A: Two static images -> 6DoF pose estimation
  FLOW B: Video trajectory estimation

Usage:
  python main.py                          # Interactive menu
  python main.py --img1 A.jpg --img2 B.jpg --out_dir results_images
  python main.py --video myvideo.mp4 --out_dir results_video
"""

import sys
import os
import argparse
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import cv2
import numpy as np


def print_header():
    """Print application header."""
    print("\n" + "=" * 70)
    print("     6DoF MOTION ESTIMATION TOOL")
    print("     Two-Image & Video Trajectory Analysis")
    print("=" * 70)


def run_two_image_mode(img1_path, img2_path, out_dir, debug=False):
    """
    FLOW A: Estimate 6DoF between two static images.
    
    Args:
        img1_path: Path to first image
        img2_path: Path to second image
        out_dir: Output directory for results
        debug: If True, save visualization plots
        
    Returns:
        True if successful, False otherwise
    """
    from src.pipeline import MotionEstimationPipeline
    
    print("\n" + "=" * 70)
    print("FLOW A: TWO-IMAGE 6DoF ESTIMATION")
    print("=" * 70)
    
    # Check inputs
    if not os.path.exists(img1_path):
        print(f"ERROR: Image 1 not found: {img1_path}")
        return False
    if not os.path.exists(img2_path):
        print(f"ERROR: Image 2 not found: {img2_path}")
        return False
    
    # Create output directory
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"\nInput Image 1: {img1_path}")
    print(f"Input Image 2: {img2_path}")
    print(f"Output Dir:    {out_dir}")
    
    # Load images
    print("\n[1/4] Loading images...")
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    
    if img1 is None:
        print(f"ERROR: Could not load image: {img1_path}")
        return False
    if img2 is None:
        print(f"ERROR: Could not load image: {img2_path}")
        return False
    
    print(f"      Image 1: {img1.shape[1]}x{img1.shape[0]}")
    print(f"      Image 2: {img2.shape[1]}x{img2.shape[0]}")
    
    # Initialize pipeline
    print("\n[2/4] Initializing pipeline...")
    h, w = img1.shape[:2]
    pipeline = MotionEstimationPipeline(
        feature_extractor="sift",
        matcher_type="flann",
        max_features=5000,
        ratio_threshold=0.75
    )
    
    # Run pipeline
    print("\n[3/4] Processing images...")
    try:
        result = pipeline.estimate_motion(img1, img2, visualize=True)
    except Exception as e:
        print(f"ERROR: Motion estimation failed: {e}")
        return False
    
    if result is None or not result.get('success', False):
        print("ERROR: Motion estimation failed!")
        if result and 'error' in result:
            print(f"       {result['error']}")
        return False
    
    # Extract 6DoF
    print("\n[4/4] Extracting 6DoF pose...")
    
    # Get rotation and translation
    R = result.get('rotation_matrix', np.eye(3))
    t = result.get('translation', np.zeros(3))
    
    # Ensure t is a flat array
    if hasattr(t, 'flatten'):
        t = t.flatten()
    
    # Get Euler angles (roll, pitch, yaw)
    from scipy.spatial.transform import Rotation as Rot
    euler = Rot.from_matrix(R).as_euler('xyz', degrees=True)
    roll, pitch, yaw = euler
    
    # Get translation components
    tx, ty, tz = t[0], t[1], t[2]
    
    # Print concise result
    print("\n" + "-" * 70)
    print("6DoF RESULT (OpenCV Convention: X-right, Y-down, Z-forward)")
    print("-" * 70)
    print(f"  Roll:  {roll:+8.3f} deg")
    print(f"  Pitch: {pitch:+8.3f} deg")
    print(f"  Yaw:   {yaw:+8.3f} deg")
    print(f"  Tx:    {tx:+8.5f} (unit vector)")
    print(f"  Ty:    {ty:+8.5f} (unit vector)")
    print(f"  Tz:    {tz:+8.5f} (unit vector)")
    print("-" * 70)
    
    # Print robotics convention as well
    print("\n" + "-" * 70)
    print("6DoF RESULT (Robotics Convention: X-forward, Y-left, Z-up)")
    print("-" * 70)
    # Convert: Robotics X = OpenCV Z, Robotics Y = -OpenCV X, Robotics Z = -OpenCV Y
    tx_rob, ty_rob, tz_rob = tz, -tx, -ty
    # For rotation, we need to transform the rotation matrix
    R_cv_to_rob = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    R_rob = R_cv_to_rob @ R @ R_cv_to_rob.T
    euler_rob = Rot.from_matrix(R_rob).as_euler('xyz', degrees=True)
    print(f"  Roll:  {euler_rob[0]:+8.3f} deg")
    print(f"  Pitch: {euler_rob[1]:+8.3f} deg")
    print(f"  Yaw:   {euler_rob[2]:+8.3f} deg")
    print(f"  Tx:    {tx_rob:+8.5f} (unit vector)")
    print(f"  Ty:    {ty_rob:+8.5f} (unit vector)")
    print(f"  Tz:    {tz_rob:+8.5f} (unit vector)")
    print("-" * 70)
    
    # Print 4x4 transformation matrix
    print("\n" + "-" * 70)
    print("TRANSFORMATION MATRIX (4x4 Homogeneous)")
    print("-" * 70)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    for i in range(4):
        print(f"  [{T[i,0]:+9.5f}  {T[i,1]:+9.5f}  {T[i,2]:+9.5f}  {T[i,3]:+9.5f}]")
    print("-" * 70)
    
    # Additional info
    inliers = result.get('num_inliers', result.get('pose_inliers', 0))
    pipeline_info = result.get('pipeline_info', {})
    total_matches = pipeline_info.get('num_matches', result.get('num_matches', 0))
    
    print(f"\nMatches: {total_matches} | Inliers: {inliers}")
    print(f"NOTE: Translation is a unit vector (scale unknown without reference)")
    
    # Save result.json
    result_data = {
        "success": True,
        "image1": os.path.basename(img1_path),
        "image2": os.path.basename(img2_path),
        "6dof_opencv": {
            "roll_deg": float(roll),
            "pitch_deg": float(pitch),
            "yaw_deg": float(yaw),
            "tx": float(tx),
            "ty": float(ty),
            "tz": float(tz)
        },
        "6dof_robotics": {
            "roll_deg": float(euler_rob[0]),
            "pitch_deg": float(euler_rob[1]),
            "yaw_deg": float(euler_rob[2]),
            "tx": float(tx_rob),
            "ty": float(ty_rob),
            "tz": float(tz_rob)
        },
        "rotation_matrix": R.tolist(),
        "translation_vector": t.tolist(),
        "transformation_matrix_4x4": T.tolist(),
        "inliers": int(inliers),
        "total_matches": int(total_matches)
    }
    
    result_json_path = os.path.join(out_dir, "result.json")
    with open(result_json_path, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, indent=2)
    print(f"\n[OK] Result saved: {result_json_path}")
    
    # Save visualization if debug or always for debugging
    if debug or True:  # Always save viz for now
        try:
            from src.utils.visualization import draw_matches
            
            # Draw and save matches visualization
            matches_img = draw_matches(
                img1, img2, 
                result.get('keypoints1', []), 
                result.get('keypoints2', []),
                result.get('matches', []),
                result.get('mask', None)
            )
            
            if matches_img is not None:
                viz_path = os.path.join(out_dir, "matches.png")
                cv2.imwrite(viz_path, matches_img)
                print(f"[OK] Visualization saved: {viz_path}")
        except Exception as e:
            print(f"[WARN] Could not save visualization: {e}")
    
    print("\n" + "=" * 70)
    print(f"OUTPUTS SAVED TO: {os.path.abspath(out_dir)}")
    print("=" * 70 + "\n")
    
    return True


def run_video_mode(video_path, out_dir):
    """
    FLOW B: Run video trajectory estimation.
    
    Args:
        video_path: Path to video file
        out_dir: Output directory for results
        
    Returns:
        True if successful, False otherwise
    """
    # Import the video tracker
    from finalSift import run_video_tracker
    
    return run_video_tracker(
        video_path=video_path,
        out_dir=out_dir,
        save_plot=True,
        save_csv=True
    )


def show_interactive_menu():
    """Show interactive menu for choosing mode."""
    print_header()
    
    while True:
        print("\nSelect mode:")
        print("  [1] FLOW A: Two static images -> 6DoF estimation")
        print("  [2] FLOW B: Video trajectory estimation")
        print("  [3] Show CLI examples")
        print("  [Q] Quit")
        
        choice = input("\nEnter choice (1/2/3/Q): ").strip().upper()
        
        if choice == '1':
            # Flow A: Two images
            print("\n--- FLOW A: Two-Image 6DoF ---")
            img1 = input("Path to image 1: ").strip().strip('"')
            img2 = input("Path to image 2: ").strip().strip('"')
            out_dir = input("Output directory (default: results_images): ").strip().strip('"')
            if not out_dir:
                out_dir = "results_images"
            
            if img1 and img2:
                success = run_two_image_mode(img1, img2, out_dir, debug=True)
                if success:
                    input("\nPress Enter to continue...")
            else:
                print("ERROR: Both image paths are required!")
        
        elif choice == '2':
            # Flow B: Video
            print("\n--- FLOW B: Video Trajectory ---")
            video = input("Path to video file: ").strip().strip('"')
            out_dir = input("Output directory (default: results_video): ").strip().strip('"')
            if not out_dir:
                out_dir = "results_video"
            
            if video:
                success = run_video_mode(video, out_dir)
                if success:
                    input("\nPress Enter to continue...")
            else:
                print("ERROR: Video path is required!")
        
        elif choice == '3':
            # Show examples
            print("\n" + "=" * 70)
            print("CLI EXAMPLES")
            print("=" * 70)
            print("\nFLOW A - Two Images:")
            print("  python main.py --img1 photo1.jpg --img2 photo2.jpg --out_dir results_images")
            print("\nFLOW B - Video:")
            print("  python main.py --video myvideo.mp4 --out_dir results_video")
            print("\nDirect Python scripts:")
            print("  python finalSift.py --video myvideo.mp4 --out_dir results_video")
            print("=" * 70)
        
        elif choice == 'Q':
            print("\nGoodbye!")
            break
        
        else:
            print("Invalid choice. Please enter 1, 2, 3, or Q.")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="6DoF Motion Estimation Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Interactive mode:
    python main.py
    
  Flow A (two images):
    python main.py --img1 photo1.jpg --img2 photo2.jpg --out_dir results_images
    
  Flow B (video):
    python main.py --video myvideo.mp4 --out_dir results_video
        """
    )
    
    # Flow A arguments
    parser.add_argument('--img1', type=str, help='Path to first image (Flow A)')
    parser.add_argument('--img2', type=str, help='Path to second image (Flow A)')
    
    # Flow B arguments
    parser.add_argument('--video', type=str, help='Path to video file (Flow B)')
    
    # Common arguments
    parser.add_argument('--out_dir', type=str, default=None,
                        help='Output directory for results')
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug output and visualizations')
    
    # If no arguments, show interactive menu
    if len(sys.argv) == 1:
        show_interactive_menu()
        return 0
    
    args = parser.parse_args()
    
    # Determine which flow to run
    if args.img1 and args.img2:
        # Flow A: Two images
        out_dir = args.out_dir or "results_images"
        success = run_two_image_mode(args.img1, args.img2, out_dir, args.debug)
        return 0 if success else 1
    
    elif args.video:
        # Flow B: Video
        out_dir = args.out_dir or "results_video"
        success = run_video_mode(args.video, out_dir)
        return 0 if success else 1
    
    elif args.img1 or args.img2:
        print("ERROR: Both --img1 and --img2 are required for Flow A")
        return 1
    
    else:
        # No valid mode specified, show help
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
