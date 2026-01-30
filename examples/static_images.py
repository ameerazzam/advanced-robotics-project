"""
Example script for 6 DoF motion estimation from two static images.

This script demonstrates how to use the MotionEstimationPipeline to:
1. Load two images
2. Extract and match features
3. Estimate camera motion (6 DoF)
4. Visualize the results

Usage:
    python examples/static_images.py [--img1 PATH] [--img2 PATH] [--feature {sift,orb}] [--visualize]
"""

import sys
import argparse
from pathlib import Path
import numpy as np

# Add parent directory to path to import src modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import MotionEstimationPipeline
from src.utils.visualization import visualize_results, create_results_summary
from src.utils.logger import setup_logger

logger = setup_logger("example", level=20)  # INFO level


def create_sample_images():
    """
    Create two sample synthetic images for testing.
    Generates checkerboard patterns with slight transformation.
    
    Returns:
        Tuple of (image1, image2)
    """
    logger.info("Creating sample synthetic images...")
    
    # Create checkerboard pattern
    size = 640
    square_size = 80
    
    # First image
    img1 = np.zeros((size, size), dtype=np.uint8)
    for i in range(0, size, square_size):
        for j in range(0, size, square_size):
            if ((i // square_size) + (j // square_size)) % 2 == 0:
                img1[i:i+square_size, j:j+square_size] = 255
    
    # Second image - translate and rotate slightly
    import cv2
    
    # Create transformation matrix (translate + rotate)
    angle = 5  # degrees
    tx, ty = 20, 10  # translation
    
    center = (size // 2, size // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    M[0, 2] += tx
    M[1, 2] += ty
    
    img2 = cv2.warpAffine(img1, M, (size, size))
    
    logger.info("Sample images created (640x640 checkerboard)")
    return img1, img2


def main():
    """Main function for static image motion estimation example."""
    parser = argparse.ArgumentParser(
        description="Estimate 6 DoF motion between two images"
    )
    parser.add_argument(
        '--img1',
        type=str,
        default=None,
        help='Path to first image (if not provided, uses synthetic images)'
    )
    parser.add_argument(
        '--img2',
        type=str,
        default=None,
        help='Path to second image (if not provided, uses synthetic images)'
    )
    parser.add_argument(
        '--feature',
        type=str,
        default='sift',
        choices=['sift', 'orb'],
        help='Feature extraction method (default: sift)'
    )
    parser.add_argument(
        '--matcher',
        type=str,
        default='flann',
        choices=['flann', 'brute_force', 'bf'],
        help='Feature matching method (default: flann)'
    )
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Show visualizations of results'
    )
    parser.add_argument(
        '--save-viz',
        type=str,
        default=None,
        help='Directory to save visualizations'
    )
    parser.add_argument(
        '--max-features',
        type=int,
        default=5000,
        help='Maximum number of features to extract (default: 5000)'
    )
    parser.add_argument(
        '--focal-factor',
        type=float,
        default=1.2,
        help='Focal length estimation factor (default: 1.2)'
    )
    parser.add_argument(
        '--ransac-threshold',
        type=float,
        default=None,
        help='RANSAC threshold for Essential matrix (default: 1.0, higher = more lenient)'
    )
    
    args = parser.parse_args()
    
    # Print header
    print("\n" + "=" * 70)
    print("6 DoF Camera Motion Estimation - Static Images Example")
    print("=" * 70 + "\n")
    
    # Get images
    if args.img1 and args.img2:
        logger.info(f"Loading images from files:")
        logger.info(f"  Image 1: {args.img1}")
        logger.info(f"  Image 2: {args.img2}")
        source1 = args.img1
        source2 = args.img2
    else:
        logger.info("No images provided, using synthetic test images")
        source1, source2 = create_sample_images()
    
    # Initialize pipeline
    logger.info("\nInitializing motion estimation pipeline...")
    logger.info(f"  Feature extractor: {args.feature.upper()}")
    logger.info(f"  Matcher: {args.matcher.upper()}")
    logger.info(f"  Max features: {args.max_features}")
    
    # Prepare motion estimator parameters if RANSAC threshold is specified
    motion_estimator_params = {}
    if args.ransac_threshold is not None:
        motion_estimator_params['ransac_threshold'] = args.ransac_threshold
        logger.info(f"  RANSAC threshold: {args.ransac_threshold}")
    
    pipeline = MotionEstimationPipeline(
        feature_extractor=args.feature,
        matcher_type=args.matcher,
        max_features=args.max_features,
        focal_length_factor=args.focal_factor,
        grayscale=False,
        motion_estimator_params=motion_estimator_params
    )
    
    print(f"\nPipeline configuration:")
    print(pipeline)
    print()
    
    # Estimate motion
    logger.info("\nRunning motion estimation pipeline...")
    try:
        result = pipeline.estimate_motion(
            source1,
            source2,
            visualize=(args.visualize or args.save_viz is not None)
        )
        
        if result['success']:
            # Print results
            print("\n" + "=" * 70)
            print("RESULTS - 6DoF POSE ESTIMATION")
            print("=" * 70)
            
            # Get OpenCV convention values (camera-centric, more intuitive)
            t_cv = result.get('translation_opencv', result['translation'])
            r_cv = result.get('rotation_opencv', result['rotation'])
            
            # Get robotics convention values
            translation = result['translation']
            rotation = result['rotation']
            
            print("\n--- OpenCV Convention (Camera-Centric) ---")
            print("    X-right, Y-down, Z-forward")
            print(f"\nTranslation (unit direction):")
            print(f"  X (right):   {t_cv[0]:10.6f}")
            print(f"  Y (down):    {t_cv[1]:10.6f}")
            print(f"  Z (forward): {t_cv[2]:10.6f}")
            
            print(f"\nRotation (degrees):")
            print(f"  Roll:  {np.rad2deg(r_cv[0]):10.2f} deg")
            print(f"  Pitch: {np.rad2deg(r_cv[1]):10.2f} deg")
            print(f"  Yaw:   {np.rad2deg(r_cv[2]):10.2f} deg")
            
            print("\n--- Robotics Convention ---")
            print("    X-forward, Y-left, Z-up")
            print(f"\nTranslation (unit direction):")
            print(f"  X (forward): {translation[0]:10.6f}")
            print(f"  Y (left):    {translation[1]:10.6f}")
            print(f"  Z (up):      {translation[2]:10.6f}")
            
            print(f"\nRotation (degrees):")
            print(f"  Roll:  {np.rad2deg(rotation[0]):10.2f} deg")
            print(f"  Pitch: {np.rad2deg(rotation[1]):10.2f} deg")
            print(f"  Yaw:   {np.rad2deg(rotation[2]):10.2f} deg")
            
            print("\n--- Statistics ---")
            print(f"  Features in image 1: {result['pipeline_info']['num_features_img1']}")
            print(f"  Features in image 2: {result['pipeline_info']['num_features_img2']}")
            print(f"  Total matches: {result['pipeline_info']['num_matches']}")
            print(f"  Inliers: {result['num_inliers']}")
            print(f"  Pose inliers: {result.get('num_pose_inliers', 'N/A')}")
            print(f"  Confidence: {result.get('confidence', 0):.2%}")
            
            print("\n" + "=" * 70)
            print("NOTE: Translation is a UNIT VECTOR (direction only).")
            print("      Scale is unknown in monocular vision.")
            print("      Use OpenCV convention for intuitive camera motion.")
            print("=" * 70 + "\n")
            
            # Visualize results
            if args.visualize or args.save_viz:
                logger.info("\nGenerating visualizations...")
                visualize_results(
                    result,
                    image1=result.get('image1'),
                    image2=result.get('image2'),
                    keypoints1=result.get('keypoints1'),
                    keypoints2=result.get('keypoints2'),
                    matches=result.get('matches'),
                    show=args.visualize,
                    save_dir=args.save_viz
                )
                
                if args.save_viz:
                    logger.info(f"Visualizations saved to: {args.save_viz}")
            
            logger.info("\nMotion estimation completed successfully!")
            return 0
            
        else:
            logger.error("Motion estimation failed!")
            return 1
            
    except Exception as e:
        logger.error(f"Error during motion estimation: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())

