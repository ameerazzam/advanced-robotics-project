"""
Test script for orb_test_video.mp4 - ROBUST VERSION
"""
from src.pipeline import MotionEstimationPipeline
from src.utils.visualization import visualize_motion_dashboard
import numpy as np
import cv2

# Your video path
VIDEO_PATH = r"C:\Users\chris\Downloads\27epny-ezgif.com-webp-to-mp4-converter.mp4"

# Settings
PROCESS_FRAMES = 30
FRAME_SKIP = 5  # INCREASED: Skip more frames to get more motion
SHOW_SAMPLE_RESULT = True

print("\n" + "="*70)
print("VIDEO MOTION ESTIMATION TEST - ROBUST MODE")
print("="*70)
print(f"\nVideo: {VIDEO_PATH}")

# Get video info
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("ERROR: Cannot open video file!")
    exit(1)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

print(f"\nVideo Info:")
print(f"  Resolution: {width}x{height}")
print(f"  Total frames: {total_frames}")
print(f"  FPS: {fps:.2f}")
print(f"  Duration: {total_frames/fps:.2f} seconds")

# TRY MULTIPLE CONFIGURATIONS
configs = [
    {
        'name': 'SIFT with relaxed ratio',
        'feature_extractor': 'sift',
        'matcher_type': 'flann',
        'max_features': 5000,
        'ratio_threshold': 0.85,  # More relaxed
        'grayscale': False
    },
    {
        'name': 'ORB with very relaxed ratio',
        'feature_extractor': 'orb',
        'matcher_type': 'brute_force',
        'max_features': 5000,
        'ratio_threshold': 0.95,  # Very relaxed
        'grayscale': False
    },
    {
        'name': 'SIFT with high features',
        'feature_extractor': 'sift',
        'matcher_type': 'flann',
        'max_features': 10000,
        'ratio_threshold': 0.9,
        'grayscale': True
    }
]

best_result = None
best_config = None
best_success_rate = 0

for config in configs:
    print(f"\n{'='*70}")
    print(f"TRYING: {config['name']}")
    print(f"{'='*70}")
    print(f"  Feature: {config['feature_extractor'].upper()}")
    print(f"  Max features: {config['max_features']}")
    print(f"  Ratio threshold: {config['ratio_threshold']}")
    print(f"  Frame skip: {FRAME_SKIP} (comparing frames {FRAME_SKIP+1} apart)")
    
    try:
        pipeline = MotionEstimationPipeline(
            feature_extractor=config['feature_extractor'],
            matcher_type=config['matcher_type'],
            max_features=config['max_features'],
            ratio_threshold=config['ratio_threshold'],
            grayscale=config['grayscale']
        )
        
        print("\nProcessing... (this may take a moment)")
        
        results = pipeline.process_video(
            VIDEO_PATH,
            frame_skip=FRAME_SKIP,
            max_frames=PROCESS_FRAMES,
            visualize=SHOW_SAMPLE_RESULT
        )
        
        successful = [r for r in results if r['success']]
        success_rate = len(successful) / len(results) if results else 0
        
        print(f"\n  ✓ Processed: {len(results)} frame pairs")
        print(f"  ✓ Successful: {len(successful)} ({success_rate*100:.1f}%)")
        
        if successful:
            avg_inliers = np.mean([r['num_inliers'] for r in successful])
            print(f"  ✓ Average inliers: {avg_inliers:.1f}")
            
            # Track best result
            if success_rate > best_success_rate:
                best_success_rate = success_rate
                best_result = results
                best_config = config
            
            print(f"  ✓ THIS WORKED!")
        else:
            print(f"  ✗ No successful matches")
            
    except Exception as e:
        print(f"  ✗ Failed: {str(e)[:100]}")
        continue

# Show best results
if best_result and best_success_rate > 0:
    print("\n" + "="*70)
    print("BEST CONFIGURATION FOUND!")
    print("="*70)
    print(f"\nWinner: {best_config['name']}")
    print(f"Success rate: {best_success_rate*100:.1f}%")
    
    successful = [r for r in best_result if r['success']]
    
    print("\n" + "="*70)
    print("DETAILED RESULTS:")
    print("="*70)
    print(f"\n{'Frame':<8} {'Status':<10} {'Inliers':<10} {'Trans X':<12} {'Trans Y':<12} {'Trans Z':<12} {'Yaw (°)':<10}")
    print("-" * 80)
    
    for i, r in enumerate(best_result[:20]):  # Show first 20
        if r['success']:
            t = r['translation']
            rot_deg = np.rad2deg(r['rotation'])
            yaw = rot_deg[2]
            print(f"{i:<8} {'SUCCESS':<10} {r['num_inliers']:<10} "
                  f"{t[0]:>11.5f} {t[1]:>11.5f} {t[2]:>11.5f} {yaw:>9.2f}")
        else:
            print(f"{i:<8} {'FAILED':<10} {'-':<10}")
    
    # Statistics
    if successful:
        print("\n" + "="*70)
        print("MOTION STATISTICS:")
        print("="*70)
        
        translations = np.array([r['translation'] for r in successful])
        rotations = np.array([np.rad2deg(r['rotation']) for r in successful])
        
        print(f"\nAverage Translation:")
        print(f"  X: {np.mean(translations[:, 0]):>8.5f} (± {np.std(translations[:, 0]):.5f})")
        print(f"  Y: {np.mean(translations[:, 1]):>8.5f} (± {np.std(translations[:, 1]):.5f})")
        print(f"  Z: {np.mean(translations[:, 2]):>8.5f} (± {np.std(translations[:, 2]):.5f})")
        
        print(f"\nAverage Rotation (degrees):")
        print(f"  Roll:  {np.mean(rotations[:, 0]):>7.2f}° (± {np.std(rotations[:, 0]):.2f}°)")
        print(f"  Pitch: {np.mean(rotations[:, 1]):>7.2f}° (± {np.std(rotations[:, 1]):.2f}°)")
        print(f"  Yaw:   {np.mean(rotations[:, 2]):>7.2f}° (± {np.std(rotations[:, 2]):.2f}°)")
    
    # Visualization
    if SHOW_SAMPLE_RESULT:
        sample = None
        for r in best_result:
            if r['success'] and 'image1' in r:
                sample = r
                break
        
        if sample:
            print("\n" + "="*70)
            print("Showing visualization...")
            print("="*70)
            visualize_motion_dashboard(
                sample,
                image1=sample['image1'],
                image2=sample['image2'],
                show=True
            )

else:
    print("\n" + "="*70)
    print("⚠️  NO CONFIGURATION WORKED!")
    print("="*70)
    print("\nPossible reasons:")
    print("  1. Video has NO motion between frames")
    print("  2. White shape is too simple/uniform (no texture)")
    print("  3. Frames are identical")
    print("\nTry:")
    print("  • Increase FRAME_SKIP to 10 or 20")
    print("  • Check if shape actually moves in video")
    print("  • Try a different video with more texture")

print("\n" + "="*70)
print("TEST COMPLETE!")
print("="*70 + "\n")