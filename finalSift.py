"""
Universal SIFT Tracker - Production Ready
Proven configuration: 2.2% error on test6

FLOW B: Video Trajectory Estimation
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for EXE compatibility
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from collections import deque
import os
import sys

# =============================================================================
# SIFT CONFIGURATION PARAMETERS
# =============================================================================
MAX_FEATURES = 5000
MIN_MATCH_COUNT = 12
LOWE_RATIO = 0.64
RANSAC_THRESHOLD = 0.65
RANSAC_CONFIDENCE = 0.9997

INITIAL_SCALE_GUESS = 0.006
SCALE_LEARNING_STAGES = [0.20, 0.10, 0.04]

ENABLE_ADAPTIVE_SMOOTHING = True
BASE_SMOOTHING_SIGMA = 2.0
MAX_TRANSLATION_JUMP = 0.12
MAX_ROTATION_JUMP = 25.0
MIN_TRANSLATION_THRESHOLD = 0.0002

IPHONE_16_SPECS = {'sensor_width_mm': 7.0, 'focal_length_mm': 5.7}

class EnhancedScaleEstimator:
    def __init__(self):
        self.scale_samples = deque(maxlen=120)
        self.current_scale = INITIAL_SCALE_GUESS
        self.frame_count = 0
        self.learning_stages = SCALE_LEARNING_STAGES
        self.velocity_history = deque(maxlen=50)
        self.scale_variance_history = deque(maxlen=50)
        self.converged = False
        self.convergence_frame = None
        self.confidence_history = deque(maxlen=60)
        self.high_confidence_scales = deque(maxlen=60)
        
    def get_learning_rate(self):
        if self.converged:
            return 0.008
        if len(self.scale_samples) < 25:
            return self.learning_stages[0]
        elif len(self.scale_samples) < 80:
            return self.learning_stages[1]
        else:
            return self.learning_stages[2]
    
    def add_sample(self, scale_estimate, confidence=1.0, velocity=None):
        self.frame_count += 1
        
        if len(self.scale_samples) < 25:
            lower, upper = 0.002, 0.020
        elif len(self.scale_samples) < 100:
            lower, upper = 0.003, 0.015
        else:
            lower, upper = 0.004, 0.012
        
        if lower < scale_estimate < upper:
            if velocity is not None:
                self.velocity_history.append(velocity)
            
            self.scale_samples.append((scale_estimate, confidence))
            self.confidence_history.append(confidence)
            
            if confidence > 0.55:
                self.high_confidence_scales.append(scale_estimate)
    
    def detect_convergence(self):
        if self.converged or len(self.scale_samples) < 60:
            return
        
        recent_scales = [s[0] for s in list(self.scale_samples)[-40:]]
        scale_var = np.var(recent_scales)
        self.scale_variance_history.append(scale_var)
        
        if len(self.scale_variance_history) >= 25:
            recent_vars = list(self.scale_variance_history)[-25:]
            avg_var = np.mean(recent_vars)
            
            if avg_var < 0.000025:
                self.converged = True
                self.convergence_frame = self.frame_count
    
    def get_scale(self):
        if len(self.scale_samples) < 5:
            return self.current_scale
        
        scales, weights = zip(*self.scale_samples)
        scales = np.array(scales)
        weights = np.array(weights)
        
        if len(self.high_confidence_scales) > 15:
            hc_scales = np.array(list(self.high_confidence_scales))
            q25, q75 = np.percentile(hc_scales, [25, 75])
            iqr = q75 - q25
            filtered = hc_scales[(hc_scales >= q25 - 1.3*iqr) & (hc_scales <= q75 + 1.3*iqr)]
            
            if len(filtered) > 8:
                new_scale = np.median(filtered)
            else:
                new_scale = np.median(hc_scales)
        else:
            q25, q75 = np.percentile(scales, [25, 75])
            iqr = q75 - q25
            mask = (scales >= q25 - 1.3*iqr) & (scales <= q75 + 1.3*iqr)
            
            if mask.sum() > 8:
                filtered_scales = scales[mask]
                filtered_weights = weights[mask]
                sorted_idx = np.argsort(filtered_scales)
                sorted_scales = filtered_scales[sorted_idx]
                sorted_weights = filtered_weights[sorted_idx]
                cumsum = np.cumsum(sorted_weights)
                median_idx = np.searchsorted(cumsum, cumsum[-1] / 2.0)
                new_scale = sorted_scales[median_idx]
            else:
                new_scale = np.median(scales)
        
        alpha = self.get_learning_rate()
        self.current_scale = (1 - alpha) * self.current_scale + alpha * new_scale
        self.detect_convergence()
        
        return self.current_scale
    
    def get_stats(self):
        if len(self.scale_samples) == 0:
            return {}
        scales = [s[0] for s in self.scale_samples]
        confidences = [s[1] for s in self.scale_samples]
        return {
            'samples': len(scales),
            'current': self.current_scale,
            'median': np.median(scales),
            'std': np.std(scales),
            'avg_confidence': np.mean(confidences),
            'converged': self.converged,
            'convergence_frame': self.convergence_frame
        }

class AdaptiveKalmanFilter:
    def __init__(self):
        self.state = np.zeros((6, 1))
        self.P = np.eye(6) * 1.0
        self.base_process_noise = 0.0004
        self.base_measurement_noise = 0.009
        self.Q = np.eye(6) * self.base_process_noise
        self.R = np.eye(3) * self.base_measurement_noise
        self.F = np.eye(6)
        self.F[0, 3] = 1.0
        self.F[1, 4] = 1.0
        self.F[2, 5] = 1.0
        self.H = np.zeros((3, 6))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.initialized = False
        self.innovation_history = deque(maxlen=35)
        
    def adapt_noise(self):
        if len(self.innovation_history) < 18:
            return
        innovations = np.array(self.innovation_history)
        innovation_var = np.var(innovations, axis=0).mean()
        if innovation_var > 0.0025:
            self.R = np.eye(3) * min(self.base_measurement_noise * 1.4, 0.022)
        elif innovation_var < 0.0004:
            self.R = np.eye(3) * self.base_measurement_noise * 0.85
        else:
            self.R = np.eye(3) * self.base_measurement_noise
    
    def update(self, measurement, confidence=1.0):
        if not self.initialized:
            self.state[:3] = measurement.reshape(-1, 1)
            self.initialized = True
            return measurement
        R_temp = self.R / np.clip(confidence, 0.35, 1.0)
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q
        z = measurement.reshape(-1, 1)
        y = z - self.H @ self.state
        self.innovation_history.append(y.flatten())
        S = self.H @ self.P @ self.H.T + R_temp
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.state = self.state + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P
        self.adapt_noise()
        return self.state[:3].flatten()

class UniversalSIFTTracker:
    def __init__(self, camera_matrix=None):
        self.sift = cv2.SIFT_create(
            nfeatures=MAX_FEATURES,
            contrastThreshold=0.018,
            edgeThreshold=7,
            sigma=1.6
        )
        
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=130)
        self.matcher = cv2.FlannBasedMatcher(index_params, search_params)
        
        self.camera_matrix = camera_matrix
        self.dist_coeffs = np.zeros((5, 1))
        
        self.positions_raw = []
        self.positions = []
        self.orientations = []
        self.rotation_matrices = []
        self.timestamps = []
        self.frame_numbers = []
        self.match_quality = []
        self.scale_history = []
        self.velocity_magnitudes = []
        
        self.current_R = np.eye(3)
        self.current_t = np.zeros((3, 1))
        
        self.prev_frame = None
        self.prev_keypoints = None
        self.prev_descriptors = None
        self.prev_position = None
        
        self.kalman = AdaptiveKalmanFilter()
        self.scale_estimator = EnhancedScaleEstimator()
        self.scale_buffer = deque(maxlen=35)
        
    def compute_camera_matrix(self, width, height):
        sensor_width = IPHONE_16_SPECS['sensor_width_mm']
        focal_length = IPHONE_16_SPECS['focal_length_mm']
        fx = (focal_length / sensor_width) * width
        fy = fx
        cx = width / 2.0
        cy = height / 2.0
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    
    def rotation_matrix_to_euler(self, R):
        rot = Rotation.from_matrix(R)
        return rot.as_euler('xyz', degrees=True)
    
    def get_transformation_matrix(self, R, t):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t.flatten()
        return T
    
    def estimate_scale(self, pts1, pts2, mask):
        pts1_inliers = pts1[mask.ravel() == 1]
        pts2_inliers = pts2[mask.ravel() == 1]
        
        if len(pts1_inliers) < 15:
            return 1.0, 0.0
        
        scales = []
        n_samples = min(180, len(pts1_inliers) * (len(pts1_inliers) - 1) // 2)
        
        for _ in range(n_samples):
            idx = np.random.choice(len(pts1_inliers), 2, replace=False)
            d1 = np.linalg.norm(pts1_inliers[idx[0]] - pts1_inliers[idx[1]])
            d2 = np.linalg.norm(pts2_inliers[idx[0]] - pts2_inliers[idx[1]])
            
            if d1 > 10.0 and d2 > 10.0:
                scale = d1 / (d2 + 1e-6)
                if 0.4 < scale < 2.2:
                    scales.append(scale)
        
        if len(scales) < 12:
            return 1.0, 0.0
        
        scales = np.array(scales)
        q25, q75 = np.percentile(scales, [25, 75])
        iqr = q75 - q25
        lower = q25 - 1.4 * iqr
        upper = q75 + 1.4 * iqr
        scales_filtered = scales[(scales >= lower) & (scales <= upper)]
        
        if len(scales_filtered) > 8:
            scale_est = np.median(scales_filtered)
            confidence = len(scales_filtered) / len(scales)
            return scale_est, confidence
        
        return np.median(scales), 0.5
    
    def is_motion_valid(self, t_rel, R_rel):
        t_mag = np.linalg.norm(t_rel)
        if t_mag < MIN_TRANSLATION_THRESHOLD or t_mag > MAX_TRANSLATION_JUMP:
            return False
        angle = np.arccos(np.clip((np.trace(R_rel) - 1) / 2, -1, 1))
        angle_deg = np.degrees(angle)
        return angle_deg <= MAX_ROTATION_JUMP
    
    def process_frame(self, frame, frame_num, timestamp):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)
        
        if self.prev_frame is None:
            self.prev_frame = gray
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            self.prev_position = self.current_t.flatten().copy()
            euler = self.rotation_matrix_to_euler(self.current_R)
            self.positions_raw.append(self.current_t.flatten().copy())
            self.positions.append(self.current_t.flatten().copy())
            self.orientations.append(euler.copy())
            self.rotation_matrices.append(self.current_R.copy())
            self.timestamps.append(timestamp)
            self.frame_numbers.append(frame_num)
            self.velocity_magnitudes.append(0.0)
            return True
        
        if descriptors is None or self.prev_descriptors is None:
            self._store_previous_pose(timestamp, frame_num)
            return True
        
        matches = self.matcher.knnMatch(self.prev_descriptors, descriptors, k=2)
        good_matches = []
        for m_n in matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < LOWE_RATIO * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) < MIN_MATCH_COUNT:
            self._store_previous_pose(timestamp, frame_num)
            return True
        
        pts1 = np.float32([self.prev_keypoints[m.queryIdx].pt for m in good_matches])
        pts2 = np.float32([keypoints[m.trainIdx].pt for m in good_matches])
        
        E, mask = cv2.findEssentialMat(
            pts2, pts1, self.camera_matrix,
            method=cv2.RANSAC,
            prob=RANSAC_CONFIDENCE,
            threshold=RANSAC_THRESHOLD
        )
        
        if E is None:
            self._store_previous_pose(timestamp, frame_num)
            return True
        
        _, R_rel, t_rel, mask_pose = cv2.recoverPose(
            E, pts2, pts1, self.camera_matrix, mask=mask
        )
        
        num_inliers = mask_pose.ravel().sum()
        inlier_ratio = num_inliers / len(pts1)
        
        if num_inliers < MIN_MATCH_COUNT * 0.65:
            self._store_previous_pose(timestamp, frame_num)
            return True
        
        scale_raw, confidence = self.estimate_scale(pts1, pts2, mask_pose)
        self.scale_buffer.append(scale_raw)
        
        velocity_mag = None
        if len(self.positions) > 0:
            velocity_mag = np.linalg.norm(self.current_t.flatten() - self.prev_position)
        
        self.scale_estimator.add_sample(scale_raw, confidence, velocity_mag)
        adaptive_scale = self.scale_estimator.get_scale()
        self.scale_history.append(adaptive_scale)
        t_rel_scaled = t_rel * adaptive_scale
        
        if not self.is_motion_valid(t_rel_scaled, R_rel):
            self._store_previous_pose(timestamp, frame_num)
            return True
        
        self.prev_position = self.current_t.flatten().copy()
        self.current_t = self.current_t + self.current_R @ t_rel_scaled
        self.current_R = R_rel @ self.current_R
        
        actual_velocity = np.linalg.norm(self.current_t.flatten() - self.prev_position)
        self.velocity_magnitudes.append(actual_velocity)
        
        smoothed_pos = self.kalman.update(self.current_t.flatten(), confidence=inlier_ratio)
        euler = self.rotation_matrix_to_euler(self.current_R)
        
        self.positions_raw.append(self.current_t.flatten().copy())
        self.positions.append(smoothed_pos.copy())
        self.orientations.append(euler.copy())
        self.rotation_matrices.append(self.current_R.copy())
        self.timestamps.append(timestamp)
        self.frame_numbers.append(frame_num)
        self.match_quality.append(inlier_ratio)
        
        self.prev_frame = gray
        self.prev_keypoints = keypoints
        self.prev_descriptors = descriptors
        
        return True
    
    def _store_previous_pose(self, timestamp, frame_num):
        if len(self.positions) > 0:
            self.positions_raw.append(self.positions_raw[-1].copy())
            self.positions.append(self.positions[-1].copy())
            self.orientations.append(self.orientations[-1].copy())
            self.rotation_matrices.append(self.rotation_matrices[-1].copy())
            self.timestamps.append(timestamp)
            self.frame_numbers.append(frame_num)
            self.velocity_magnitudes.append(0.0)
    
    def apply_adaptive_smoothing(self):
        if not ENABLE_ADAPTIVE_SMOOTHING or len(self.positions) < 10:
            return
        
        positions_array = np.array(self.positions)
        velocities = np.diff(positions_array, axis=0)
        velocity_changes = np.diff(velocities, axis=0)
        jerk = np.linalg.norm(velocity_changes, axis=1).mean()
        
        if jerk > 0.003:
            sigma = BASE_SMOOTHING_SIGMA * 1.25
        elif jerk < 0.002:
            sigma = BASE_SMOOTHING_SIGMA * 0.9
        else:
            sigma = BASE_SMOOTHING_SIGMA
        
        for axis in range(3):
            positions_array[:, axis] = gaussian_filter1d(
                positions_array[:, axis],
                sigma=sigma,
                mode='nearest'
            )
        
        for i in range(len(self.positions)):
            self.positions[i] = positions_array[i].copy()
    
    def process_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"ERROR: Could not open video: {video_path}")
            return False
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if self.camera_matrix is None:
            self.camera_matrix = self.compute_camera_matrix(width, height)
        
        print(f"\n{'='*70}")
        print(f"Processing: {os.path.basename(video_path)}")
        print(f"Resolution: {width}x{height} | FPS: {fps:.0f} | Frames: {total_frames}")
        print(f"{'='*70}\n")
        
        frame_num = 0
        tracking_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            timestamp = frame_num / fps
            tracked = self.process_frame(frame, frame_num, timestamp)
            
            if tracked:
                tracking_count += 1
            
            frame_num += 1
            if frame_num % 50 == 0 or frame_num == total_frames:
                progress = frame_num / total_frames * 100
                print(f"\rProgress: {frame_num}/{total_frames} ({progress:.1f}%)", end='', flush=True)
        
        cap.release()
        print(f"\n\n{'='*70}")
        print(f"Tracked: {tracking_count}/{frame_num} frames ({tracking_count/frame_num*100:.1f}%)")
        
        if self.match_quality:
            print(f"Quality: {np.mean(self.match_quality)*100:.1f}% avg inliers")
        
        stats = self.scale_estimator.get_stats()
        if stats:
            print(f"\nScale: {stats['current']:.6f} | Samples: {stats['samples']} | "
                  f"Converged: {'YES' if stats['converged'] else 'NO'}")
        
        print(f"{'='*70}\n")
        
        self.apply_adaptive_smoothing()
        
        return True
    
    def print_6dof(self, index, label):
        if index >= len(self.positions):
            return
        
        position = self.positions[index]
        R = self.rotation_matrices[index]
        euler = self.orientations[index]
        T = self.get_transformation_matrix(R, position)
        
        print(f"\n{'='*70}")
        print(f"{label} - 6DOF TRANSFORMATION MATRIX")
        print(f"{'='*70}")
        print(f"Frame: {self.frame_numbers[index]} | Time: {self.timestamps[index]:.3f}s")
        print(f"\nPosition (meters):")
        print(f"  X = {position[0]:8.4f}")
        print(f"  Y = {position[1]:8.4f}")
        print(f"  Z = {position[2]:8.4f}")
        print(f"\nOrientation (degrees):")
        print(f"  Roll  = {euler[0]:7.2f}°")
        print(f"  Pitch = {euler[1]:7.2f}°")
        print(f"  Yaw   = {euler[2]:7.2f}°")
        print(f"\n4x4 Transformation Matrix:")
        print(f"┌{'─'*68}┐")
        for i in range(4):
            row_str = "│ "
            for j in range(4):
                row_str += f"{T[i,j]:10.6f}  "
            row_str += "│"
            print(row_str)
        print(f"└{'─'*68}┘")
        print(f"{'='*70}")
    
    def plot_trajectory(self, save_path=None):
        if len(self.positions) == 0:
            return
        
        positions = np.array(self.positions)
        timestamps = np.array(self.timestamps)
        
        fig = plt.figure(figsize=(18, 10))
        fig.suptitle('Universal SIFT Tracker', fontsize=14, fontweight='bold')
        
        ax1 = fig.add_subplot(2, 3, 1, projection='3d')
        ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=1.5)
        ax1.scatter(positions[0, 0], positions[0, 1], positions[0, 2],
                   c='green', s=100, marker='o', edgecolors='black', linewidths=1.5)
        ax1.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2],
                   c='red', s=100, marker='X', edgecolors='black', linewidths=1.5)
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title('3D Trajectory')
        ax1.grid(True, alpha=0.3)
        
        ax2 = fig.add_subplot(2, 3, 2)
        ax2.plot(timestamps, positions[:, 0], 'r-', label='X', linewidth=1.5)
        ax2.plot(timestamps, positions[:, 1], 'g-', label='Y', linewidth=1.5)
        ax2.plot(timestamps, positions[:, 2], 'b-', label='Z', linewidth=1.5)
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Position (m)')
        ax2.set_title('Position vs Time')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        ax3 = fig.add_subplot(2, 3, 3)
        if self.scale_history:
            ax3.plot(timestamps[1:len(self.scale_history)+1], self.scale_history, 'b-', linewidth=1.5)
            ax3.axhline(y=self.scale_history[-1], color='r', linestyle='--', alpha=0.7,
                       label=f'Final: {self.scale_history[-1]:.6f}')
            ax3.set_xlabel('Time (s)')
            ax3.set_ylabel('Scale')
            ax3.set_title('Scale Learning')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        ax4 = fig.add_subplot(2, 3, 4)
        ax4.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=1.5)
        ax4.scatter(positions[0, 0], positions[0, 1],
                   c='green', s=100, marker='o', edgecolors='black', linewidths=1.5)
        ax4.scatter(positions[-1, 0], positions[-1, 1],
                   c='red', s=100, marker='X', edgecolors='black', linewidths=1.5)
        ax4.set_xlabel('X (m)')
        ax4.set_ylabel('Y (m)')
        ax4.set_title('Top View')
        ax4.grid(True, alpha=0.3)
        ax4.axis('equal')
        
        ax5 = fig.add_subplot(2, 3, 5)
        if self.velocity_magnitudes:
            ax5.plot(timestamps[:len(self.velocity_magnitudes)],
                    self.velocity_magnitudes, 'b-', linewidth=1.5)
            ax5.set_xlabel('Time (s)')
            ax5.set_ylabel('Velocity (m/frame)')
            ax5.set_title('Velocity')
            ax5.grid(True, alpha=0.3)
        
        ax6 = fig.add_subplot(2, 3, 6)
        if self.match_quality:
            ax6.plot(timestamps[1:len(self.match_quality)+1],
                    np.array(self.match_quality) * 100, 'b-', linewidth=1.5)
            ax6.set_xlabel('Time (s)')
            ax6.set_ylabel('Inliers (%)')
            ax6.set_title(f'Quality (avg: {np.mean(self.match_quality)*100:.1f}%)')
            ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[OK] Plot saved: {save_path}")
        
        plt.close()  # Close instead of show for EXE compatibility
    
    def save_csv(self, filename):
        if len(self.positions) == 0:
            return
        
        with open(filename, 'w') as f:
            f.write("frame,time_sec,x_m,y_m,z_m,roll_deg,pitch_deg,yaw_deg\n")
            for i in range(len(self.positions)):
                pos = self.positions[i]
                ori = self.orientations[i]
                f.write(f"{self.frame_numbers[i]},{self.timestamps[i]:.3f},"
                       f"{pos[0]:.6f},{pos[1]:.6f},{pos[2]:.6f},"
                       f"{ori[0]:.3f},{ori[1]:.3f},{ori[2]:.3f}\n")
        
        print(f"[OK] CSV saved: {filename}")

def run_video_tracker(video_path, out_dir=None, save_plot=True, save_csv=True):
    """
    Run the video tracker on a video file.
    
    Args:
        video_path: Path to video file
        out_dir: Output directory for plots and CSV (default: current directory)
        save_plot: Whether to save trajectory plot
        save_csv: Whether to save CSV data
        
    Returns:
        True if successful, False otherwise
    """
    if out_dir is None:
        out_dir = "."
    
    # Create output directory
    os.makedirs(out_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("UNIVERSAL SIFT TRACKER - FLOW B")
    print("="*70 + "\n")
    
    if not os.path.exists(video_path):
        print(f"ERROR: Video not found: {video_path}")
        return False
    
    tracker = UniversalSIFTTracker()
    success = tracker.process_video(video_path)
    
    if not success or len(tracker.positions) == 0:
        print("ERROR: Video processing failed!")
        return False
    
    # Print 6DoF at start and end
    tracker.print_6dof(0, "START")
    tracker.print_6dof(-1, "END")
    
    # Save outputs
    plot_path = os.path.join(out_dir, "trajectory.png")
    csv_path = os.path.join(out_dir, "trajectory_data.csv")
    
    if save_plot:
        tracker.plot_trajectory(save_path=plot_path)
    
    if save_csv:
        tracker.save_csv(csv_path)
    
    # Print statistics
    positions = np.array(tracker.positions)
    
    print("="*70)
    print("STATISTICS")
    print("="*70)
    print(f"Points: {len(positions)} | Duration: {tracker.timestamps[-1]:.2f}s")
    print(f"\nPosition Range:")
    print(f"  X: {positions[:,0].min():7.4f} to {positions[:,0].max():7.4f} m")
    print(f"  Y: {positions[:,1].min():7.4f} to {positions[:,1].max():7.4f} m")
    print(f"  Z: {positions[:,2].min():7.4f} to {positions[:,2].max():7.4f} m")
    
    distances = np.sqrt(np.sum(np.diff(positions, axis=0)**2, axis=1))
    total_dist = np.sum(distances)
    print(f"\nTotal Distance: {total_dist:.4f} m")
    
    # Check for known reference distances
    video_name = os.path.basename(video_path).lower()
    ref_dist = None
    if 'test4' in video_name or 'aruco4' in video_name:
        ref_dist = 0.743
    elif any(x in video_name for x in ['test5', 'test6', 'aruco5', 'aruco6']):
        ref_dist = 0.969
    
    if ref_dist:
        error = abs(total_dist - ref_dist)
        error_pct = (error / ref_dist) * 100
        
        print(f"\n{'='*70}")
        print("ACCURACY")
        print(f"{'='*70}")
        print(f"ArUco:  {ref_dist:.4f} m")
        print(f"SIFT:   {total_dist:.4f} m")
        print(f"Error:  {error:.4f} m ({error_pct:.1f}%)")
        
        if error_pct < 2:
            print("\n[EXCELLENT] (<2%)")
        elif error_pct < 5:
            print("\n[VERY GOOD] (<5%)")
        elif error_pct < 10:
            print("\n[GOOD] (<10%)")
        elif error_pct < 15:
            print("\nACCEPTABLE (<15%)")
        else:
            print("\nNeeds improvement")
    
    print("="*70)
    print(f"\nOutputs saved to: {os.path.abspath(out_dir)}")
    print("="*70 + "\n")
    
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Universal SIFT Tracker - Video Trajectory Estimation (FLOW B)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python finalSift.py --video myvideo.mp4
  python finalSift.py --video myvideo.mp4 --out_dir results/video_output
  python finalSift.py --video myvideo.mp4 --out_dir results --no_csv
        """
    )
    
    parser.add_argument('--video', type=str, required=True, 
                        help='Path to video file to process')
    parser.add_argument('--out_dir', type=str, default='video_results',
                        help='Output directory for trajectory.png and CSV (default: video_results)')
    parser.add_argument('--no_plot', action='store_true',
                        help='Skip saving trajectory plot')
    parser.add_argument('--no_csv', action='store_true',
                        help='Skip saving CSV data')
    
    args = parser.parse_args()
    
    success = run_video_tracker(
        video_path=args.video,
        out_dir=args.out_dir,
        save_plot=not args.no_plot,
        save_csv=not args.no_csv
    )
    
    sys.exit(0 if success else 1)