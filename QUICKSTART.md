# Quick Start Guide - 6 DoF Motion Estimation System

This guide will help you get started with the 6 DoF camera motion estimation system.

## Installation

1. **Install Dependencies**

```bash
pip install -r requirements.txt
```

Note: The requirements include OpenCV, NumPy, Matplotlib, and optional PyTorch for deep learning features.

## Basic Usage

### Example 1: Estimate Motion Between Two Images

```python
from src.pipeline import MotionEstimationPipeline

# Initialize the pipeline
pipeline = MotionEstimationPipeline(
    feature_extractor='sift',  # or 'orb'
    matcher_type='flann'       # or 'brute_force'
)

# Estimate motion between two images
result = pipeline.estimate_motion('image1.jpg', 'image2.jpg')

# Print results
print(f"Translation: {result['translation']}")
print(f"Rotation (degrees): {np.rad2deg(result['rotation'])}")
print(f"Success: {result['success']}")
print(f"Confidence: {result.get('confidence', 0):.2%}")
```

### Example 2: Run the Demo Script

The project includes a complete example script:

```bash
# Using synthetic test images
python examples/static_images.py --visualize

# Using your own images
python examples/static_images.py --img1 path/to/image1.jpg --img2 path/to/image2.jpg --visualize

# Using ORB features instead of SIFT
python examples/static_images.py --img1 image1.jpg --img2 image2.jpg --feature orb --visualize

# Save visualizations to a directory
python examples/static_images.py --img1 image1.jpg --img2 image2.jpg --save-viz ./output
```

### Example 3: Custom Camera Calibration

If you have camera calibration parameters:

```python
from src.pipeline import MotionEstimationPipeline

# Initialize with custom camera parameters
pipeline = MotionEstimationPipeline(
    camera_params={
        'fx': 718.856,  # focal length x
        'fy': 718.856,  # focal length y
        'cx': 607.1928, # principal point x
        'cy': 185.2157  # principal point y
    }
)

result = pipeline.estimate_motion('image1.jpg', 'image2.jpg')
```

### Example 4: Process Image Sequence

```python
from src.pipeline import MotionEstimationPipeline

pipeline = MotionEstimationPipeline()

# Process multiple images
image_paths = ['img1.jpg', 'img2.jpg', 'img3.jpg', 'img4.jpg']
results = pipeline.process_image_sequence(image_paths)

# Each result contains motion from frame i to frame i+1
for i, result in enumerate(results):
    print(f"Frame {i} -> {i+1}:")
    print(f"  Translation: {result['translation']}")
    print(f"  Rotation: {np.rad2deg(result['rotation'])} degrees")
```

### Example 5: Process Video File

```python
from src.pipeline import MotionEstimationPipeline

pipeline = MotionEstimationPipeline(max_features=2000)

# Process video (every frame)
results = pipeline.process_video('video.mp4', frame_skip=0)

# Process video (every 5th frame for faster processing)
results = pipeline.process_video('video.mp4', frame_skip=4)

# Limit number of frames
results = pipeline.process_video('video.mp4', frame_skip=0, max_frames=100)
```

### Example 6: Comprehensive Dashboard Visualization (NEW!)

The system now includes a professional dashboard that shows everything in one view:

```python
from src.pipeline import MotionEstimationPipeline
from src.utils.visualization import visualize_motion_dashboard

pipeline = MotionEstimationPipeline()

# Get result with visualization data
result = pipeline.estimate_motion('image1.jpg', 'image2.jpg', visualize=True)

# Show comprehensive dashboard (automatically used when using visualize_results)
visualize_motion_dashboard(
    result,
    image1=result['image1'],
    image2=result['image2'],
    show=True,
    save_path='./dashboard.png'
)
```

**The dashboard includes:**
- **Top Row**: Your two images side by side
- **Middle Left**: 3D visualization of camera poses showing the transformation
- **Middle Right**: Bar charts for Translation (X, Y, Z) and Rotation (Roll, Pitch, Yaw)
- **Bottom**: Detailed text summary with statistics

This is perfect for presentations and reports!

### Example 7: Feature Matches Visualization

```python
from src.pipeline import MotionEstimationPipeline
from src.utils.visualization import visualize_results

pipeline = MotionEstimationPipeline()

# Get result with visualization data
result = pipeline.estimate_motion('image1.jpg', 'image2.jpg', visualize=True)

# Visualize all components (matches, dashboard, etc.)
visualize_results(
    result,
    image1=result['image1'],
    image2=result['image2'],
    keypoints1=result['keypoints1'],
    keypoints2=result['keypoints2'],
    matches=result['matches'],
    show=True,
    save_dir='./visualizations'
)
```

## Understanding the Output

The `estimate_motion` method returns a dictionary with the following keys:

- `translation`: 3D translation vector [X, Y, Z] (relative scale)
- `rotation`: Euler angles [roll, pitch, yaw] in radians
- `rotation_matrix`: 3x3 rotation matrix
- `success`: Boolean indicating if estimation succeeded
- `num_inliers`: Number of inlier matches after RANSAC
- `confidence`: Confidence score (0-1)
- `scale_ambiguous`: Always True for monocular vision

**Important Note**: Monocular vision has scale ambiguity. The translation magnitude is relative, not absolute. The direction is correct, but the scale is unknown.

## Running Tests

Run all unit tests:

```bash
pytest
```

Run with coverage:

```bash
pytest --cov=src --cov-report=html
```

Run specific test file:

```bash
pytest tests/test_pipeline.py
```

## Configuration Options

### Feature Extractors

- `sift`: Scale-Invariant Feature Transform (best quality, slower)
- `orb`: Oriented FAST and Rotated BRIEF (faster, good for real-time)
- `superpoint`: Deep learning-based (not yet implemented)

### Matchers

- `flann`: Fast Library for Approximate Nearest Neighbors (recommended for SIFT)
- `brute_force` or `bf`: Brute-force matcher (recommended for ORB)

### Pipeline Parameters

```python
pipeline = MotionEstimationPipeline(
    feature_extractor='sift',      # Feature type
    matcher_type='flann',          # Matcher type
    max_features=5000,             # Max features to extract
    ratio_threshold=0.75,          # Lowe's ratio test threshold
    focal_length_factor=1.2,       # Generic focal length estimation
    grayscale=False,               # Convert to grayscale
    target_size=None,              # Resize images (width, height)
)
```

## Troubleshooting

### Issue: "No features detected"
- Try increasing `max_features`
- Ensure images have sufficient texture/patterns
- Try a different feature extractor (SIFT vs ORB)

### Issue: "Insufficient matches"
- Increase `ratio_threshold` (e.g., 0.8 or 0.9)
- Ensure images have overlapping content
- Check if images are too different

### Issue: "Motion estimation failed"
- Ensure at least 8 good matches
- Images might be too different
- Try adjusting RANSAC thresholds

## Next Steps

1. Read the full [README.md](README.md) for detailed information
2. Check the [examples/](examples/) directory for more examples
3. Explore the [tests/](tests/) directory to understand the API
4. Modify pipeline parameters for your specific use case
5. Extend to live video processing (pipeline is designed for easy extension)

## Project Structure

```
.
├── src/
│   ├── core/                  # Core algorithms
│   │   ├── feature_extractor.py
│   │   ├── feature_matcher.py
│   │   ├── motion_estimator.py
│   │   └── camera_calibration.py
│   ├── utils/                 # Utilities
│   │   ├── image_loader.py
│   │   ├── visualization.py
│   │   └── logger.py
│   └── pipeline.py           # Main pipeline
├── tests/                     # Unit tests
├── examples/                  # Example scripts
├── requirements.txt
└── README.md
```

## Support

For issues, questions, or contributions, please refer to the project documentation.

