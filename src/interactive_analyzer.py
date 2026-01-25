"""
Interactive Video Analyzer - Dynamic parameter tuning through user Q&A.

This module provides an interactive console interface that asks users about
their video characteristics to automatically tune trajectory estimation parameters.

Key features:
- Console-based Q&A for video characteristics
- Auto-detection of video properties (resolution, FPS, etc.)
- Smart parameter mapping based on user answers
- Optional scale calibration from real-world references
- Preset profiles for common scenarios
"""

import cv2
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from .utils.logger import get_logger

logger = get_logger(__name__)


class SceneType(Enum):
    """Type of scene being filmed."""
    INDOOR = "indoor"
    OUTDOOR = "outdoor"
    MIXED = "mixed"


class DepthRange(Enum):
    """Approximate depth range to subjects in the video."""
    CLOSE = "close"          # 0.5-3 meters (desk, close objects)
    ROOM = "room"            # 3-10 meters (typical room)
    OUTDOOR_NEAR = "outdoor_near"  # 10-50 meters (outdoor nearby)
    OUTDOOR_FAR = "outdoor_far"    # 50+ meters (far scenery)


class CameraMotion(Enum):
    """Type of camera motion/mounting."""
    HANDHELD = "handheld"           # Hand-held, some shake
    HANDHELD_STABLE = "handheld_stable"  # Hand-held with stabilization
    TRIPOD = "tripod"               # Tripod mounted, very stable
    DRONE = "drone"                 # Aerial drone footage
    VEHICLE = "vehicle"             # Vehicle mounted (car, robot)
    WALKING = "walking"             # Walking with camera


class MotionPattern(Enum):
    """Expected motion pattern."""
    LINEAR = "linear"               # Moving in one direction
    CURVED = "curved"               # Curved path
    CIRCULAR = "circular"           # Circular/orbiting motion
    EXPLORATION = "exploration"     # Random exploration
    PANNING = "panning"             # Mostly rotation, little translation


class VideoStability(Enum):
    """How stable is the video."""
    SHAKY = "shaky"                 # Lots of shake/jitter
    MODERATE = "moderate"           # Some shake
    STABLE = "stable"               # Very stable footage


@dataclass
class VideoMetadata:
    """Auto-detected video metadata."""
    path: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float
    estimated_motion: float = 0.0  # Average motion between frames
    feature_density: float = 0.0   # How many features detected
    brightness: float = 0.0        # Average brightness


@dataclass
class UserAnswers:
    """User's answers to the questionnaire."""
    scene_type: SceneType = SceneType.INDOOR
    depth_range: DepthRange = DepthRange.ROOM
    camera_motion: CameraMotion = CameraMotion.HANDHELD
    motion_pattern: MotionPattern = MotionPattern.LINEAR
    stability: VideoStability = VideoStability.MODERATE
    reference_distance: Optional[float] = None  # Real-world scale reference (meters)
    reference_description: Optional[str] = None  # What the reference is


@dataclass
class EstimatorParameters:
    """Parameters for VideoTrajectoryEstimator."""
    min_inliers: int = 20
    keyframe_motion_threshold: float = 30.0
    keyframe_min_frames: int = 10
    smoothing_window: int = 7
    scale_method: str = 'flow_magnitude'
    fixed_step_size: float = 1.0
    rotation_weight: float = 0.3
    dominant_direction_threshold: float = 0.6
    # Computed scale factor based on user input
    scale_factor: float = 1.0


# Preset profiles for quick selection
PRESETS: Dict[str, Dict[str, Any]] = {
    "indoor_handheld": {
        "description": "Indoor scene, hand-held camera (room walkthrough)",
        "scene_type": SceneType.INDOOR,
        "depth_range": DepthRange.ROOM,
        "camera_motion": CameraMotion.HANDHELD,
        "motion_pattern": MotionPattern.EXPLORATION,
        "stability": VideoStability.MODERATE,
    },
    "indoor_stable": {
        "description": "Indoor scene, stable camera (tripod/stabilized)",
        "scene_type": SceneType.INDOOR,
        "depth_range": DepthRange.ROOM,
        "camera_motion": CameraMotion.HANDHELD_STABLE,
        "motion_pattern": MotionPattern.LINEAR,
        "stability": VideoStability.STABLE,
    },
    "outdoor_walking": {
        "description": "Outdoor scene, walking with camera",
        "scene_type": SceneType.OUTDOOR,
        "depth_range": DepthRange.OUTDOOR_NEAR,
        "camera_motion": CameraMotion.WALKING,
        "motion_pattern": MotionPattern.LINEAR,
        "stability": VideoStability.MODERATE,
    },
    "outdoor_drone": {
        "description": "Aerial drone footage",
        "scene_type": SceneType.OUTDOOR,
        "depth_range": DepthRange.OUTDOOR_FAR,
        "camera_motion": CameraMotion.DRONE,
        "motion_pattern": MotionPattern.CURVED,
        "stability": VideoStability.STABLE,
    },
    "close_inspection": {
        "description": "Close-up inspection of objects (desk, table)",
        "scene_type": SceneType.INDOOR,
        "depth_range": DepthRange.CLOSE,
        "camera_motion": CameraMotion.HANDHELD,
        "motion_pattern": MotionPattern.EXPLORATION,
        "stability": VideoStability.SHAKY,
    },
    "panning_shot": {
        "description": "Mostly panning/rotating, little translation",
        "scene_type": SceneType.MIXED,
        "depth_range": DepthRange.ROOM,
        "camera_motion": CameraMotion.TRIPOD,
        "motion_pattern": MotionPattern.PANNING,
        "stability": VideoStability.STABLE,
    },
}


class InteractiveVideoAnalyzer:
    """
    Interactive analyzer that guides users through video configuration.
    
    This class provides:
    1. Auto-detection of video properties
    2. Interactive Q&A for scene characteristics
    3. Smart parameter mapping based on answers
    4. Optional scale calibration
    """
    
    def __init__(self):
        """Initialize the interactive analyzer."""
        self.metadata: Optional[VideoMetadata] = None
        self.user_answers: Optional[UserAnswers] = None
        self.parameters: Optional[EstimatorParameters] = None
        
    def analyze_video(self, video_path: str) -> VideoMetadata:
        """
        Auto-detect video properties from the file.
        
        Args:
            video_path: Path to video file
            
        Returns:
            VideoMetadata with detected properties
        """
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Basic properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        # Analyze first few frames for motion and features
        motion_magnitudes = []
        feature_counts = []
        brightness_values = []
        
        prev_gray = None
        frame_count = 0
        sample_interval = max(1, total_frames // 10)  # Sample ~10 frames
        
        while frame_count < min(100, total_frames):
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % sample_interval == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Brightness
                brightness_values.append(np.mean(gray))
                
                # Feature density
                corners = cv2.goodFeaturesToTrack(gray, maxCorners=500, qualityLevel=0.01, minDistance=10)
                if corners is not None:
                    feature_counts.append(len(corners))
                
                # Motion estimation
                if prev_gray is not None:
                    flow = cv2.calcOpticalFlowFarneback(
                        prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                    )
                    magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
                    motion_magnitudes.append(np.median(magnitude))
                
                prev_gray = gray
            
            frame_count += 1
        
        cap.release()
        
        self.metadata = VideoMetadata(
            path=str(path),
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration_seconds=duration,
            estimated_motion=np.mean(motion_magnitudes) if motion_magnitudes else 0.0,
            feature_density=np.mean(feature_counts) if feature_counts else 0.0,
            brightness=np.mean(brightness_values) if brightness_values else 128.0
        )
        
        logger.info(f"Analyzed video: {width}x{height}, {fps:.1f}fps, {duration:.1f}s")
        
        return self.metadata
    
    def print_video_info(self) -> None:
        """Print detected video information."""
        if self.metadata is None:
            print("No video analyzed yet.")
            return
        
        m = self.metadata
        print("\n" + "="*60)
        print("VIDEO ANALYSIS RESULTS")
        print("="*60)
        print(f"  File: {Path(m.path).name}")
        print(f"  Resolution: {m.width}x{m.height}")
        print(f"  Frame Rate: {m.fps:.1f} FPS")
        print(f"  Duration: {m.duration_seconds:.1f} seconds ({m.total_frames} frames)")
        print(f"  Avg Motion: {m.estimated_motion:.1f} pixels/frame")
        print(f"  Feature Density: {m.feature_density:.0f} features/frame")
        print(f"  Brightness: {m.brightness:.0f}/255")
        print("="*60)
    
    def ask_questions(self) -> UserAnswers:
        """
        Interactive Q&A session to understand video characteristics.
        
        Returns:
            UserAnswers with user's responses
        """
        print("\n" + "="*60)
        print("VIDEO CHARACTERISTICS QUESTIONNAIRE")
        print("="*60)
        print("Please answer the following questions about your video.")
        print("This helps optimize the trajectory estimation parameters.\n")
        
        # Check for preset first
        preset_answer = self._ask_preset_question()
        if preset_answer:
            answers = self._apply_preset(preset_answer)
            # Still ask about scale reference
            ref_dist, ref_desc = self._ask_scale_reference()
            answers.reference_distance = ref_dist
            answers.reference_description = ref_desc
            self.user_answers = answers
            return answers
        
        # Full questionnaire
        answers = UserAnswers()
        
        # Q1: Scene Type
        answers.scene_type = self._ask_scene_type()
        
        # Q2: Depth Range
        answers.depth_range = self._ask_depth_range()
        
        # Q3: Camera Motion
        answers.camera_motion = self._ask_camera_motion()
        
        # Q4: Motion Pattern
        answers.motion_pattern = self._ask_motion_pattern()
        
        # Q5: Stability
        answers.stability = self._ask_stability()
        
        # Q6: Scale Reference (optional)
        ref_dist, ref_desc = self._ask_scale_reference()
        answers.reference_distance = ref_dist
        answers.reference_description = ref_desc
        
        self.user_answers = answers
        return answers
    
    def _ask_preset_question(self) -> Optional[str]:
        """Ask if user wants to use a preset."""
        print("Would you like to use a preset profile for quick setup?")
        print("  0. No, I'll answer detailed questions")
        
        for i, (key, preset) in enumerate(PRESETS.items(), 1):
            print(f"  {i}. {preset['description']}")
        
        while True:
            try:
                choice = input("\nYour choice [0-6]: ").strip()
                if choice == "" or choice == "0":
                    return None
                
                idx = int(choice) - 1
                if 0 <= idx < len(PRESETS):
                    return list(PRESETS.keys())[idx]
                else:
                    print("Invalid choice. Please try again.")
            except ValueError:
                print("Please enter a number.")
    
    def _apply_preset(self, preset_name: str) -> UserAnswers:
        """Apply a preset profile."""
        preset = PRESETS[preset_name]
        print(f"\n✓ Applied preset: {preset['description']}")
        
        return UserAnswers(
            scene_type=preset["scene_type"],
            depth_range=preset["depth_range"],
            camera_motion=preset["camera_motion"],
            motion_pattern=preset["motion_pattern"],
            stability=preset["stability"],
        )
    
    def _ask_scene_type(self) -> SceneType:
        """Ask about scene type."""
        print("\n[Q1] What type of scene is in your video?")
        print("  1. Indoor (rooms, buildings)")
        print("  2. Outdoor (streets, nature)")
        print("  3. Mixed (both indoor and outdoor)")
        
        while True:
            choice = input("Your choice [1-3]: ").strip()
            if choice == "1":
                return SceneType.INDOOR
            elif choice == "2":
                return SceneType.OUTDOOR
            elif choice == "3":
                return SceneType.MIXED
            print("Please enter 1, 2, or 3.")
    
    def _ask_depth_range(self) -> DepthRange:
        """Ask about depth range."""
        print("\n[Q2] What is the approximate distance to the main subjects?")
        print("  1. Close (0.5-3 meters) - desk, close objects")
        print("  2. Room (3-10 meters) - typical room distance")
        print("  3. Outdoor near (10-50 meters) - nearby outdoor scenes")
        print("  4. Outdoor far (50+ meters) - distant scenery")
        
        while True:
            choice = input("Your choice [1-4]: ").strip()
            if choice == "1":
                return DepthRange.CLOSE
            elif choice == "2":
                return DepthRange.ROOM
            elif choice == "3":
                return DepthRange.OUTDOOR_NEAR
            elif choice == "4":
                return DepthRange.OUTDOOR_FAR
            print("Please enter 1, 2, 3, or 4.")
    
    def _ask_camera_motion(self) -> CameraMotion:
        """Ask about camera motion type."""
        print("\n[Q3] How was the camera held/mounted?")
        print("  1. Handheld (normal, some shake)")
        print("  2. Handheld with stabilization (gimbal, steady hand)")
        print("  3. Tripod mounted (very stable)")
        print("  4. Drone (aerial footage)")
        print("  5. Vehicle mounted (car, robot)")
        print("  6. Walking with camera")
        
        while True:
            choice = input("Your choice [1-6]: ").strip()
            choices = {
                "1": CameraMotion.HANDHELD,
                "2": CameraMotion.HANDHELD_STABLE,
                "3": CameraMotion.TRIPOD,
                "4": CameraMotion.DRONE,
                "5": CameraMotion.VEHICLE,
                "6": CameraMotion.WALKING,
            }
            if choice in choices:
                return choices[choice]
            print("Please enter 1-6.")
    
    def _ask_motion_pattern(self) -> MotionPattern:
        """Ask about expected motion pattern."""
        print("\n[Q4] What kind of motion does the camera make?")
        print("  1. Linear (moving in mostly one direction)")
        print("  2. Curved (following a curved path)")
        print("  3. Circular (orbiting around something)")
        print("  4. Exploration (random movement, looking around)")
        print("  5. Panning (mostly rotating, little actual movement)")
        
        while True:
            choice = input("Your choice [1-5]: ").strip()
            choices = {
                "1": MotionPattern.LINEAR,
                "2": MotionPattern.CURVED,
                "3": MotionPattern.CIRCULAR,
                "4": MotionPattern.EXPLORATION,
                "5": MotionPattern.PANNING,
            }
            if choice in choices:
                return choices[choice]
            print("Please enter 1-5.")
    
    def _ask_stability(self) -> VideoStability:
        """Ask about video stability."""
        print("\n[Q5] How stable is the video?")
        print("  1. Shaky (lots of hand shake/jitter)")
        print("  2. Moderate (some shake, mostly stable)")
        print("  3. Stable (very smooth footage)")
        
        while True:
            choice = input("Your choice [1-3]: ").strip()
            if choice == "1":
                return VideoStability.SHAKY
            elif choice == "2":
                return VideoStability.MODERATE
            elif choice == "3":
                return VideoStability.STABLE
            print("Please enter 1, 2, or 3.")
    
    def _ask_scale_reference(self) -> Tuple[Optional[float], Optional[str]]:
        """Ask about scale reference for calibration."""
        print("\n[Q6] SCALE CALIBRATION (Optional but recommended)")
        print("Do you know the real-world distance to any object in the scene?")
        print("This helps convert the trajectory to real-world units (meters).")
        print("Example: 'The wall is about 3 meters away'")
        print("")
        print("  1. Yes, I can provide a reference distance")
        print("  2. No, use relative units (arbitrary scale)")
        
        while True:
            choice = input("Your choice [1-2]: ").strip()
            if choice == "2" or choice == "":
                return None, None
            elif choice == "1":
                break
            print("Please enter 1 or 2.")
        
        # Get the reference
        print("\nDescribe what the reference object is:")
        description = input("  (e.g., 'the wall', 'the door', 'the table'): ").strip()
        
        print("What is the approximate distance to it (in meters)?")
        while True:
            try:
                distance = float(input("  Distance in meters: ").strip())
                if distance > 0:
                    return distance, description
                print("Distance must be positive.")
            except ValueError:
                print("Please enter a number.")
    
    def compute_parameters(self) -> EstimatorParameters:
        """
        Compute optimal estimator parameters based on user answers.
        
        Returns:
            EstimatorParameters tuned for the video characteristics
        """
        if self.user_answers is None:
            raise ValueError("No user answers. Run ask_questions() first.")
        
        a = self.user_answers
        p = EstimatorParameters()
        
        # === SCALE FACTOR based on depth range ===
        # This affects the magnitude of movement in the output
        depth_scale_map = {
            DepthRange.CLOSE: 0.3,         # Close objects = smaller movements
            DepthRange.ROOM: 1.0,          # Room distance = default
            DepthRange.OUTDOOR_NEAR: 3.0,  # Outdoor = larger movements
            DepthRange.OUTDOOR_FAR: 10.0,  # Far = much larger movements
        }
        p.scale_factor = depth_scale_map.get(a.depth_range, 1.0)
        
        # If user provided reference distance, use it for scale
        if a.reference_distance is not None:
            # Use reference distance as the scale factor
            # This means 1 unit of optical flow ≈ reference_distance meters
            p.scale_factor = a.reference_distance / 3.0  # Normalize to ~3m baseline
        
        # === SMOOTHING based on stability ===
        stability_smoothing_map = {
            VideoStability.SHAKY: 11,      # Lots of smoothing for shaky video
            VideoStability.MODERATE: 7,    # Medium smoothing
            VideoStability.STABLE: 3,      # Light smoothing for stable video
        }
        p.smoothing_window = stability_smoothing_map.get(a.stability, 7)
        
        # === ROTATION WEIGHT based on motion type ===
        # Lower = ignore rotation more (good for hand shake)
        motion_rotation_map = {
            CameraMotion.HANDHELD: 0.2,        # Lots of hand shake
            CameraMotion.HANDHELD_STABLE: 0.3, # Some shake
            CameraMotion.TRIPOD: 0.5,          # Include rotation
            CameraMotion.DRONE: 0.4,           # Some rotation matters
            CameraMotion.VEHICLE: 0.3,         # Vibration
            CameraMotion.WALKING: 0.2,         # Walking shake
        }
        p.rotation_weight = motion_rotation_map.get(a.camera_motion, 0.3)
        
        # === DOMINANT DIRECTION based on motion pattern ===
        pattern_dominant_map = {
            MotionPattern.LINEAR: 0.7,      # Strong filter for linear
            MotionPattern.CURVED: 0.5,      # Moderate filter
            MotionPattern.CIRCULAR: 0.4,    # Less filter for complex motion
            MotionPattern.EXPLORATION: 0.3, # Minimal filter
            MotionPattern.PANNING: 0.8,     # Strong filter (mostly rotation)
        }
        p.dominant_direction_threshold = pattern_dominant_map.get(a.motion_pattern, 0.6)
        
        # === MIN INLIERS based on scene and motion ===
        # Indoor with features = can require more inliers
        # Outdoor/fast motion = be more permissive
        if a.scene_type == SceneType.INDOOR:
            p.min_inliers = 25
        else:
            p.min_inliers = 15
        
        if a.camera_motion in [CameraMotion.DRONE, CameraMotion.VEHICLE]:
            p.min_inliers = max(10, p.min_inliers - 5)  # More permissive for fast motion
        
        # === KEYFRAME THRESHOLD based on motion ===
        motion_keyframe_map = {
            CameraMotion.HANDHELD: 25.0,
            CameraMotion.HANDHELD_STABLE: 30.0,
            CameraMotion.TRIPOD: 40.0,
            CameraMotion.DRONE: 35.0,
            CameraMotion.VEHICLE: 30.0,
            CameraMotion.WALKING: 25.0,
        }
        p.keyframe_motion_threshold = motion_keyframe_map.get(a.camera_motion, 30.0)
        
        # Adjust for stability
        if a.stability == VideoStability.SHAKY:
            p.keyframe_motion_threshold *= 0.8  # Switch keyframes more often
        elif a.stability == VideoStability.STABLE:
            p.keyframe_motion_threshold *= 1.2  # Switch less often
        
        # === SCALE METHOD ===
        if a.reference_distance is not None:
            p.scale_method = 'fixed'
            p.fixed_step_size = p.scale_factor
        else:
            p.scale_method = 'flow_magnitude'
        
        # === KEYFRAME MIN FRAMES based on FPS ===
        if self.metadata is not None and self.metadata.fps > 0:
            # Adjust keyframe_min_frames based on FPS
            # Higher FPS = more frames between keyframes
            p.keyframe_min_frames = max(5, int(self.metadata.fps / 3))
        
        self.parameters = p
        return p
    
    def print_parameters(self) -> None:
        """Print the computed parameters."""
        if self.parameters is None:
            print("No parameters computed yet.")
            return
        
        p = self.parameters
        print("\n" + "="*60)
        print("OPTIMIZED PARAMETERS")
        print("="*60)
        print(f"  Scale Factor: {p.scale_factor:.2f}")
        print(f"  Scale Method: {p.scale_method}")
        if p.scale_method == 'fixed':
            print(f"  Fixed Step Size: {p.fixed_step_size:.2f}")
        print(f"  Smoothing Window: {p.smoothing_window}")
        print(f"  Rotation Weight: {p.rotation_weight:.2f}")
        print(f"  Dominant Direction Threshold: {p.dominant_direction_threshold:.2f}")
        print(f"  Min Inliers: {p.min_inliers}")
        print(f"  Keyframe Threshold: {p.keyframe_motion_threshold:.1f} px")
        print(f"  Keyframe Min Frames: {p.keyframe_min_frames}")
        print("="*60)
    
    def print_interpretation_guide(self) -> None:
        """Print guidance on how to interpret the results."""
        if self.user_answers is None:
            return
        
        a = self.user_answers
        
        print("\n" + "="*60)
        print("HOW TO INTERPRET RESULTS")
        print("="*60)
        
        # Scale interpretation
        if a.reference_distance is not None:
            print(f"  Scale: 1 unit ≈ {a.reference_distance:.1f} meters")
            print(f"         (based on your reference: '{a.reference_description}')")
        else:
            depth_interpretation = {
                DepthRange.CLOSE: "1 unit ≈ 0.3 meters (estimated)",
                DepthRange.ROOM: "1 unit ≈ 1 meter (estimated)",
                DepthRange.OUTDOOR_NEAR: "1 unit ≈ 3 meters (estimated)",
                DepthRange.OUTDOOR_FAR: "1 unit ≈ 10 meters (estimated)",
            }
            print(f"  Scale: {depth_interpretation.get(a.depth_range, 'arbitrary units')}")
            print("         (Note: Without a reference, scale is approximate)")
        
        # Motion interpretation
        pattern_info = {
            MotionPattern.LINEAR: "Expect a roughly straight trajectory",
            MotionPattern.CURVED: "Expect smooth curves in the trajectory",
            MotionPattern.CIRCULAR: "Expect a loop or arc pattern",
            MotionPattern.EXPLORATION: "Expect varied directions",
            MotionPattern.PANNING: "Expect minimal translation (mostly rotation)",
        }
        print(f"\n  Motion: {pattern_info.get(a.motion_pattern, '')}")
        
        # Quality expectations
        if a.stability == VideoStability.SHAKY:
            print("\n  Note: Shaky video may have some noise in trajectory.")
            print("        Heavy smoothing has been applied to compensate.")
        
        print("="*60)
    
    def get_estimator_kwargs(self) -> Dict[str, Any]:
        """
        Get keyword arguments for VideoTrajectoryEstimator constructor.
        
        Returns:
            Dictionary of parameters for VideoTrajectoryEstimator
        """
        if self.parameters is None:
            raise ValueError("No parameters computed. Run compute_parameters() first.")
        
        p = self.parameters
        return {
            'min_inliers': p.min_inliers,
            'keyframe_motion_threshold': p.keyframe_motion_threshold,
            'keyframe_min_frames': p.keyframe_min_frames,
            'smoothing_window': p.smoothing_window,
            'scale_method': p.scale_method,
            'fixed_step_size': p.fixed_step_size,
            'rotation_weight': p.rotation_weight,
            'dominant_direction_threshold': p.dominant_direction_threshold,
        }
    
    def run_interactive_session(self, video_path: str) -> Dict[str, Any]:
        """
        Run a complete interactive session.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with estimator kwargs and metadata
        """
        # Step 1: Analyze video
        print(f"\nAnalyzing video: {video_path}")
        self.analyze_video(video_path)
        self.print_video_info()
        
        # Step 2: Ask questions
        self.ask_questions()
        
        # Step 3: Compute parameters
        self.compute_parameters()
        self.print_parameters()
        
        # Step 4: Print interpretation guide
        self.print_interpretation_guide()
        
        return {
            'estimator_kwargs': self.get_estimator_kwargs(),
            'metadata': self.metadata,
            'user_answers': self.user_answers,
            'parameters': self.parameters,
        }


def quick_analyze(video_path: str, preset: str = None) -> Dict[str, Any]:
    """
    Quick analysis with optional preset.
    
    Args:
        video_path: Path to video file
        preset: Optional preset name (e.g., 'indoor_handheld')
        
    Returns:
        Dictionary with estimator kwargs
    """
    analyzer = InteractiveVideoAnalyzer()
    analyzer.analyze_video(video_path)
    
    if preset and preset in PRESETS:
        p = PRESETS[preset]
        analyzer.user_answers = UserAnswers(
            scene_type=p["scene_type"],
            depth_range=p["depth_range"],
            camera_motion=p["camera_motion"],
            motion_pattern=p["motion_pattern"],
            stability=p["stability"],
        )
    else:
        # Default to indoor_handheld if no preset
        analyzer.user_answers = UserAnswers()
    
    analyzer.compute_parameters()
    return analyzer.get_estimator_kwargs()
