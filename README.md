# 6DoF Camera Motion Estimation System

A production-ready system for estimating 6 Degrees of Freedom (6DoF) camera motion using SIFT-based visual odometry. This project provides two main workflows:

- **FLOW A**: Estimate 6DoF pose between two static images
- **FLOW B**: Track camera trajectory through an entire video

---

## Table of Contents

1. [Features](#features)
2. [Installation](#installation)
3. [Quick Start](#quick-start)
4. [How It Works](#how-it-works)
5. [Project Structure](#project-structure)
6. [Usage Guide](#usage-guide)
7. [Building Executables](#building-executables)
8. [Configuration](#configuration)
9. [Roadmap](#roadmap)
10. [License](#license)

---

## Features

- **SIFT Feature Extraction**: Robust scale-invariant feature detection (5000 features)
- **FLANN Matching**: Fast approximate nearest neighbor matching with Lowe's ratio test
- **Essential Matrix Estimation**: RANSAC-based outlier rejection
- **Adaptive Scale Estimation**: Learning-based scale factor with convergence detection
- **Adaptive Kalman Filtering**: Noise-adaptive position smoothing
- **6DoF Output**: Full transformation matrix (rotation + translation)
- **Dual Convention Support**: OpenCV (camera-centric) and Robotics (world-centric)
- **Visualization**: 3D trajectory plots, position graphs, quality metrics
- **CSV Export**: Frame-by-frame position and orientation data
- **Standalone EXE**: Build portable executables with PyInstaller

---

## Installation

### Requirements

- Python 3.8+
- OpenCV with contrib modules
- NumPy, SciPy, Matplotlib

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Dependencies List

```
opencv-python>=4.8.0
opencv-contrib-python>=4.8.0
numpy>=1.24.0
matplotlib>=3.7.0
scipy>=1.10.0
Pillow>=10.0.0
```

---

## Quick Start

### Interactive Mode

Run without arguments for an interactive menu:

```bash
python main.py
```

### FLOW A: Two Static Images

Estimate 6DoF pose between two images:

```bash
python main.py --img1 photo1.jpg --img2 photo2.jpg --out_dir results_images
```

**Output:**
- `result.json` - 6DoF pose data (rotation, translation, transformation matrix)
- `matches.png` - Feature matching visualization

### FLOW B: Video Trajectory

Track camera trajectory through a video:

```bash
python main.py --video myvideo.mp4 --out_dir results_video
```

Or use the dedicated video tracker directly:

```bash
python finalSift.py --video myvideo.mp4 --out_dir results_video
```

**Output:**
- `trajectory.png` - 3D trajectory visualization with multiple plots
- `trajectory_data.csv` - Frame-by-frame position and orientation

---

## How It Works

### Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         INPUT                                           │
│              (Two Images or Video Frames)                               │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  1. FEATURE EXTRACTION (SIFT)                                           │
│     - Detect keypoints using Scale-Invariant Feature Transform          │
│     - Extract 128-dimensional descriptors                               │
│     - Apply CLAHE for contrast enhancement                              │
│     - Max 5000 features per frame                                       │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  2. FEATURE MATCHING (FLANN + Lowe's Ratio Test)                        │
│     - KD-Tree based approximate nearest neighbor search                 │
│     - Lowe's ratio test (threshold: 0.64) to filter ambiguous matches   │
│     - Minimum 12 matches required                                       │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  3. ESSENTIAL MATRIX ESTIMATION                                         │
│     - RANSAC with 99.97% confidence                                     │
│     - Threshold: 0.65 pixels                                            │
│     - Encodes rotation and translation up to scale                      │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  4. POSE RECOVERY                                                       │
│     - Decompose Essential matrix into R and t                           │
│     - Select correct solution using cheirality check                    │
│     - Translation is a unit vector (scale unknown)                      │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  5. SCALE ESTIMATION (Video only)                                       │
│     - Measure feature point distances between frames                    │
│     - Adaptive learning rate (20% → 10% → 4% → 0.8%)                    │
│     - IQR-based outlier filtering                                       │
│     - Convergence detection when variance stabilizes                    │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  6. TRAJECTORY SMOOTHING (Video only)                                   │
│     - Adaptive Kalman Filter with dynamic noise estimation              │
│     - Gaussian smoothing with jerk-adaptive sigma                       │
│     - Motion validation (max translation: 0.12m, max rotation: 25°)     │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         OUTPUT                                          │
│  - 4x4 Transformation Matrix                                            │
│  - Position (X, Y, Z) in meters                                         │
│  - Orientation (Roll, Pitch, Yaw) in degrees                            │
│  - Trajectory plot and CSV data                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Key Algorithms

#### 1. SIFT Feature Extraction
SIFT (Scale-Invariant Feature Transform) detects keypoints that are invariant to:
- Scale changes
- Rotation
- Illumination changes
- Minor viewpoint changes

Parameters used:
- `nfeatures=5000` - Maximum features to detect
- `contrastThreshold=0.018` - Sensitivity to low-contrast regions
- `edgeThreshold=7` - Filter edge-like features
- `sigma=1.6` - Gaussian blur for scale-space

#### 2. Feature Matching
FLANN (Fast Library for Approximate Nearest Neighbors) with:
- KD-Tree index (5 trees)
- 130 checks per search
- Lowe's ratio test at 0.64 threshold

#### 3. Essential Matrix
The Essential matrix `E` encodes the epipolar geometry:
```
E = t× · R
```
Where `t×` is the skew-symmetric matrix of translation and `R` is rotation.

#### 4. Scale Estimation
Since monocular vision cannot determine absolute scale, we use an adaptive approach:
- Sample pairwise distances between matched points
- Apply IQR filtering to remove outliers
- Use weighted median with confidence-based weights
- Adaptive learning rate that decreases as more samples are collected

#### 5. Kalman Filtering
6-state Kalman filter for position smoothing:
- States: [x, y, z, vx, vy, vz]
- Adaptive measurement noise based on innovation statistics
- Automatic noise covariance adjustment

---

## Project Structure

```
├── main.py                    # Unified CLI entry point
├── finalSift.py               # Video trajectory tracker (FLOW B)
├── build_exe.py               # PyInstaller build script
├── requirements.txt           # Python dependencies
├── README.md                  # This file
│
├── src/                       # Core library
│   ├── __init__.py
│   ├── pipeline.py            # Main orchestrator
│   ├── core/
│   │   ├── feature_extractor.py    # SIFT/ORB extraction
│   │   ├── feature_matcher.py      # FLANN/BF matching
│   │   ├── motion_estimator.py     # Essential matrix & pose
│   │   └── camera_calibration.py   # Camera intrinsics
│   └── utils/
│       ├── image_loader.py         # Image I/O
│       ├── visualization.py        # Plotting utilities
│       └── logger.py               # Logging setup
│
├── examples/
│   └── static_images.py       # Example: two-image estimation
│
├── tests/                     # Unit tests
│   ├── test_feature_extractor.py
│   ├── test_feature_matcher.py
│   ├── test_motion_estimator.py
│   └── ...
│
└── dist/                      # Built executables (after build)
    ├── motion_6dof.exe
    └── sift_tracker.exe
```

---

## Usage Guide

### Command Line Interface

#### Main Tool (main.py)

```bash
# Interactive mode
python main.py

# Two-image mode (FLOW A)
python main.py --img1 image1.jpg --img2 image2.jpg --out_dir results

# Video mode (FLOW B)
python main.py --video myvideo.mp4 --out_dir results
```

#### Video Tracker (finalSift.py)

```bash
python finalSift.py --video myvideo.mp4 --out_dir results

# Options:
#   --video      Path to video file (REQUIRED)
#   --out_dir    Output directory (default: video_results)
#   --no_plot    Skip saving trajectory plot
#   --no_csv     Skip saving CSV data
```

### Python API

```python
from src.pipeline import MotionEstimationPipeline

# Initialize pipeline
pipeline = MotionEstimationPipeline(
    feature_extractor='sift',
    matcher_type='flann',
    max_features=5000,
    ratio_threshold=0.75
)

# Estimate motion between two images
result = pipeline.estimate_motion('img1.jpg', 'img2.jpg')

# Access results
print(f"Translation: {result['translation']}")
print(f"Rotation (rad): {result['rotation']}")
print(f"Rotation Matrix:\n{result['rotation_matrix']}")
```

---

## Building Executables

The project includes a build script to create standalone executables using PyInstaller.

### Prerequisites

```bash
pip install pyinstaller
```

### Build Process

```bash
python build_exe.py
```

This creates two executables in the `dist/` folder:

1. **motion_6dof.exe** - Full unified tool (interactive menu + both flows)
2. **sift_tracker.exe** - Standalone video tracker (FLOW B only)

### How the EXE Build Works

The `build_exe.py` script:

1. **Checks PyInstaller**: Verifies PyInstaller is installed
2. **Bundles Dependencies**: Includes all required Python packages
3. **Includes Source Files**: Packages the `src/` directory and `finalSift.py`
4. **Hidden Imports**: Explicitly includes scipy, matplotlib, cv2, etc.
5. **Single File**: Uses `--onefile` to create a single portable executable

Key PyInstaller options used:

```python
cmd = [
    'pyinstaller',
    '--name=motion_6dof',
    '--onefile',                              # Single executable
    '--console',                              # Keep console for output
    '--add-data=src;src',                     # Include src folder
    '--add-data=finalSift.py;.',              # Include video tracker
    '--hidden-import=scipy.spatial.transform', # Explicit imports
    '--hidden-import=matplotlib.backends.backend_agg',
    '--collect-submodules=scipy',             # Collect all scipy
]
```

### Using the Executables

```bash
# Interactive mode
motion_6dof.exe

# Two-image mode
motion_6dof.exe --img1 a.jpg --img2 b.jpg --out_dir results

# Video mode
motion_6dof.exe --video video.mp4 --out_dir results

# Standalone video tracker
sift_tracker.exe --video video.mp4 --out_dir results
```

---

## Configuration

### Camera Calibration

Default: Uses iPhone 16 camera specs (7mm sensor, 5.7mm focal length)

Custom calibration:

```python
pipeline = MotionEstimationPipeline(
    camera_params={
        'fx': 718.856,   # focal length x (pixels)
        'fy': 718.856,   # focal length y (pixels)
        'cx': 607.1928,  # principal point x
        'cy': 185.2157   # principal point y
    }
)
```

### Algorithm Parameters

In `finalSift.py`:

```python
# Feature detection
MAX_FEATURES = 5000
MIN_MATCH_COUNT = 12
LOWE_RATIO = 0.64

# RANSAC
RANSAC_THRESHOLD = 0.65
RANSAC_CONFIDENCE = 0.9997

# Scale estimation
INITIAL_SCALE_GUESS = 0.006
SCALE_LEARNING_STAGES = [0.20, 0.10, 0.04]

# Motion validation
MAX_TRANSLATION_JUMP = 0.12    # meters
MAX_ROTATION_JUMP = 25.0       # degrees
MIN_TRANSLATION_THRESHOLD = 0.0002
```

---

## Roadmap

### Current Version (v1.0)

- [x] SIFT feature extraction and matching
- [x] Essential matrix estimation with RANSAC
- [x] 6DoF pose recovery
- [x] Two-image mode (FLOW A)
- [x] Video trajectory mode (FLOW B)
- [x] Adaptive scale estimation
- [x] Kalman filtering
- [x] CSV and plot export
- [x] Standalone EXE build

### Planned Features (v2.0)

- [ ] **ORB-SLAM Integration**: Full SLAM pipeline with loop closure
- [ ] **Deep Learning Features**: SuperPoint/SuperGlue integration
- [ ] **Real-time Processing**: Live camera feed support
- [ ] **GPU Acceleration**: CUDA support for feature extraction
- [ ] **Multi-camera Support**: Stereo and multi-camera rigs
- [ ] **IMU Fusion**: Integrate accelerometer/gyroscope data
- [ ] **Point Cloud Export**: 3D reconstruction output

### Future Ideas (v3.0)

- [ ] **Web Interface**: Browser-based visualization dashboard
- [ ] **ROS Integration**: Robot Operating System compatibility
- [ ] **Mobile App**: Android/iOS companion app
- [ ] **AR/VR Support**: Unity/Unreal Engine plugins

---

## Testing

Run the test suite:

```bash
# All tests
pytest tests/

# With coverage
pytest tests/ --cov=src --cov-report=html

# Specific test file
pytest tests/test_motion_estimator.py -v
```

---

## Accuracy Notes

The system has been tested against ArUco marker ground truth:
- **test6.mp4**: 2.2% error (0.969m reference)
- Best results with smooth camera motion and textured scenes

Factors affecting accuracy:
- Scene texture (more texture = better)
- Motion magnitude (small motions harder to track)
- Lighting conditions
- Camera quality

---

## License

MIT License

---

## Contributors

Advanced Robotics Project Team

---

## Acknowledgments

- OpenCV for computer vision algorithms
- SciPy for scientific computing
- PyInstaller for executable building
