# 6 DoF Camera Motion Estimation System

A modular system for estimating 6 degrees of freedom (6 DoF) camera motion between two images using hybrid classical and deep learning approaches.

## Features

- **Hybrid Feature Extraction**: Support for SIFT, ORB, and deep learning-based features
- **Robust Feature Matching**: Ratio test and RANSAC-based outlier rejection
- **6 DoF Estimation**: Computes camera translation (X, Y, Z) and rotation (roll, pitch, yaw)
- **Modular Architecture**: Easy to extend and customize
- **Visualization Tools**: Display matched features and transformation results
- **Video-Ready**: Designed for easy extension to live video processing

## Installation

1. Clone the repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from src.pipeline import MotionEstimationPipeline
from src.utils.visualization import visualize_results

# Initialize pipeline
pipeline = MotionEstimationPipeline(
    feature_extractor='sift',  # or 'orb', 'superpoint'
    matcher_type='flann'
)

# Estimate motion between two images
result = pipeline.estimate_motion('image1.jpg', 'image2.jpg')

# Print results
print(f"Translation: X={result['translation'][0]:.3f}, "
      f"Y={result['translation'][1]:.3f}, Z={result['translation'][2]:.3f}")
print(f"Rotation: Roll={result['rotation'][0]:.3f}, "
      f"Pitch={result['rotation'][1]:.3f}, Yaw={result['rotation'][2]:.3f}")

# Visualize matches
visualize_results(result)
```

## Project Structure

```
project/
├── src/
│   ├── core/
│   │   ├── feature_extractor.py      # Feature extraction
│   │   ├── feature_matcher.py        # Feature matching
│   │   ├── motion_estimator.py       # 6 DoF calculation
│   │   └── camera_calibration.py     # Camera model
│   ├── utils/
│   │   ├── image_loader.py           # Image loading
│   │   ├── visualization.py          # Visualization
│   │   └── logger.py                 # Logging utilities
│   └── pipeline.py                   # Main pipeline
├── tests/                            # Unit tests
├── examples/
│   └── static_images.py              # Example usage
├── requirements.txt
└── README.md
```

## Configuration

The system uses a generic camera model by default (estimated focal length = 1.2 × image width). You can provide custom camera calibration parameters:

```python
pipeline = MotionEstimationPipeline(
    camera_params={
        'fx': 718.856,  # focal length x
        'fy': 718.856,  # focal length y
        'cx': 607.1928, # principal point x
        'cy': 185.2157  # principal point y
    }
)
```

## Testing

Run tests with pytest:

```bash
pytest tests/
```

## Future Extensions

- Live video capture and processing
- Temporal filtering for smoother trajectories
- Scale recovery (monocular scale ambiguity)
- Integration with SLAM systems

## License

MIT License
