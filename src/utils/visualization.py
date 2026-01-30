"""
Visualization utilities for displaying matches and motion estimation results.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path
import logging

from .logger import get_logger

logger = get_logger(__name__)


def draw_matches(
    image1: np.ndarray,
    image2: np.ndarray,
    keypoints1: List[cv2.KeyPoint],
    keypoints2: List[cv2.KeyPoint],
    matches: List[cv2.DMatch],
    title: str = "Feature Matches",
    max_matches: Optional[int] = None,
    show: bool = True,
    save_path: Optional[str] = None
) -> np.ndarray:
    """
    Draw feature matches between two images.
    
    Args:
        image1: First image
        image2: Second image
        keypoints1: Keypoints from first image
        keypoints2: Keypoints from second image
        matches: List of DMatch objects
        title: Plot title
        max_matches: Maximum number of matches to display (for clarity)
        show: Whether to display the image
        save_path: Optional path to save the visualization
        
    Returns:
        Image with matches drawn
    """
    # Limit matches for display if requested
    if max_matches is not None and len(matches) > max_matches:
        matches_to_draw = matches[:max_matches]
        logger.debug(f"Displaying {max_matches} out of {len(matches)} matches")
    else:
        matches_to_draw = matches
    
    # Ensure images are in uint8 format for drawing
    img1_draw = _prepare_image_for_drawing(image1)
    img2_draw = _prepare_image_for_drawing(image2)
    
    # Draw matches
    match_img = cv2.drawMatches(
        img1_draw, keypoints1,
        img2_draw, keypoints2,
        matches_to_draw,
        None,
        matchColor=(0, 255, 0),  # Green for matches
        singlePointColor=(255, 0, 0),  # Red for keypoints
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    
    if show or save_path:
        plt.figure(figsize=(16, 8))
        plt.imshow(match_img)
        plt.title(f"{title} ({len(matches)} matches)")
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
            logger.info(f"Saved matches visualization to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    return match_img


def draw_keypoints(
    image: np.ndarray,
    keypoints: List[cv2.KeyPoint],
    title: str = "Detected Keypoints",
    show: bool = True,
    save_path: Optional[str] = None
) -> np.ndarray:
    """
    Draw keypoints on an image.
    
    Args:
        image: Input image
        keypoints: List of keypoints to draw
        title: Plot title
        show: Whether to display the image
        save_path: Optional path to save the visualization
        
    Returns:
        Image with keypoints drawn
    """
    img_draw = _prepare_image_for_drawing(image)
    
    # Draw keypoints
    img_keypoints = cv2.drawKeypoints(
        img_draw,
        keypoints,
        None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    
    if show or save_path:
        plt.figure(figsize=(12, 8))
        plt.imshow(img_keypoints)
        plt.title(f"{title} ({len(keypoints)} keypoints)")
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
            logger.info(f"Saved keypoints visualization to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    return img_keypoints


def draw_inliers_outliers(
    image1: np.ndarray,
    image2: np.ndarray,
    points1: np.ndarray,
    points2: np.ndarray,
    inlier_mask: np.ndarray,
    title: str = "Inliers vs Outliers",
    show: bool = True,
    save_path: Optional[str] = None
) -> np.ndarray:
    """
    Draw matches colored by inlier/outlier status.
    
    Args:
        image1: First image
        image2: Second image
        points1: Matched points from first image
        points2: Matched points from second image
        inlier_mask: Boolean mask indicating inliers (True) vs outliers (False)
        title: Plot title
        show: Whether to display the image
        save_path: Optional path to save the visualization
        
    Returns:
        Image with inliers/outliers visualization
    """
    img1_draw = _prepare_image_for_drawing(image1)
    img2_draw = _prepare_image_for_drawing(image2)
    
    # Create side-by-side image
    h1, w1 = img1_draw.shape[:2]
    h2, w2 = img2_draw.shape[:2]
    h = max(h1, h2)
    w = w1 + w2
    
    vis_img = np.zeros((h, w, 3), dtype=np.uint8)
    vis_img[:h1, :w1] = img1_draw
    vis_img[:h2, w1:w1+w2] = img2_draw
    
    # Draw matches
    inlier_mask = inlier_mask.ravel()
    for i, (p1, p2, is_inlier) in enumerate(zip(points1, points2, inlier_mask)):
        pt1 = tuple(p1.astype(int))
        pt2 = tuple((p2 + [w1, 0]).astype(int))
        
        # Green for inliers, red for outliers
        color = (0, 255, 0) if is_inlier else (255, 0, 0)
        
        cv2.line(vis_img, pt1, pt2, color, 1)
        cv2.circle(vis_img, pt1, 3, color, -1)
        cv2.circle(vis_img, pt2, 3, color, -1)
    
    num_inliers = int(np.sum(inlier_mask))
    num_outliers = len(inlier_mask) - num_inliers
    
    if show or save_path:
        plt.figure(figsize=(16, 8))
        plt.imshow(vis_img)
        plt.title(
            f"{title} (Inliers: {num_inliers}, Outliers: {num_outliers})"
        )
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
            logger.info(f"Saved inliers/outliers visualization to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    return vis_img


def draw_3d_camera_poses(
    ax: plt.Axes,
    translation: np.ndarray,
    rotation_matrix: np.ndarray,
    scale: float = 0.3
):
    """
    Draw two camera poses in 3D space showing the transformation.
    
    Args:
        ax: 3D matplotlib axes
        translation: Translation vector [X, Y, Z]
        rotation_matrix: 3x3 rotation matrix
        scale: Scale factor for camera visualization
    """
    # Camera 1 (origin) - reference frame
    origin = np.array([0, 0, 0])
    
    # Camera 1 coordinate axes (identity rotation)
    axes1 = np.eye(3) * scale
    colors = ['r', 'g', 'b']  # X=red, Y=green, Z=blue
    labels = ['X₁', 'Y₁', 'Z₁']
    
    # Draw Camera 1 axes
    for i, (color, label) in enumerate(zip(colors, labels)):
        ax.quiver(origin[0], origin[1], origin[2],
                 axes1[0, i], axes1[1, i], axes1[2, i],
                 color=color, arrow_length_ratio=0.3, linewidth=2, alpha=0.8,
                 label=f'Camera 1 {label}')
    
    # Camera 2 position and orientation
    camera2_pos = translation.flatten()
    axes2 = (rotation_matrix @ np.eye(3)) * scale
    
    # Draw Camera 2 axes
    labels2 = ['X₂', 'Y₂', 'Z₂']
    for i, (color, label) in enumerate(zip(colors, labels2)):
        ax.quiver(camera2_pos[0], camera2_pos[1], camera2_pos[2],
                 axes2[0, i], axes2[1, i], axes2[2, i],
                 color=color, arrow_length_ratio=0.3, linewidth=2, alpha=0.6,
                 linestyle='--', label=f'Camera 2 {label}')
    
    # Draw translation vector
    ax.quiver(origin[0], origin[1], origin[2],
             camera2_pos[0], camera2_pos[1], camera2_pos[2],
             color='black', arrow_length_ratio=0.15, linewidth=3,
             label='Translation')
    
    # Draw camera pyramids to represent cameras
    def draw_camera_pyramid(pos, R, size=0.1, color='cyan', alpha=0.3):
        # Camera pyramid vertices (in camera frame)
        pts = np.array([
            [0, 0, 0],  # apex
            [-size, -size, size*2],
            [size, -size, size*2],
            [size, size, size*2],
            [-size, size, size*2],
        ])
        # Transform to world frame
        pts = (R @ pts.T).T + pos
        
        # Draw pyramid edges
        edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
        for edge in edges:
            points = pts[list(edge)]
            ax.plot3D(*points.T, color=color, alpha=alpha, linewidth=1.5)
    
    draw_camera_pyramid(origin, np.eye(3), color='blue', alpha=0.4)
    draw_camera_pyramid(camera2_pos, rotation_matrix, color='red', alpha=0.4)
    
    # Set labels and title
    ax.set_xlabel('X (relative scale)', fontsize=10, fontweight='bold')
    ax.set_ylabel('Y (relative scale)', fontsize=10, fontweight='bold')
    ax.set_zlabel('Z (relative scale)', fontsize=10, fontweight='bold')
    ax.set_title('3D Camera Pose Transformation\n(Translation scale is relative, NOT cm/m)', fontsize=12, fontweight='bold')
    
    # Set equal aspect ratio
    max_range = max(abs(camera2_pos).max(), scale) * 1.5
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range, max_range])
    
    # Add legend
    ax.legend(loc='upper right', fontsize=8)
    
    # Set viewing angle
    ax.view_init(elev=20, azim=45)
    ax.grid(True, alpha=0.3)


def visualize_motion_dashboard(
    result: Dict[str, Any],
    image1: Optional[np.ndarray] = None,
    image2: Optional[np.ndarray] = None,
    show: bool = True,
    save_path: Optional[str] = None
):
    """
    Create a comprehensive dashboard visualization of motion estimation results.
    
    Shows:
    - Top: Two images side by side
    - Middle Left: 3D camera pose visualization
    - Middle Right: Bar charts for translation and rotation
    - Bottom: Text summary
    
    Args:
        result: Motion estimation result dictionary
        image1: Optional first image for display
        image2: Optional second image for display
        show: Whether to display the result
        save_path: Optional path to save the visualization
    """
    # Extract data
    translation = result['translation']
    rotation = result['rotation']
    rotation_matrix = result['rotation_matrix']
    
    # Convert rotation to degrees
    roll_deg = np.rad2deg(rotation[0])
    pitch_deg = np.rad2deg(rotation[1])
    yaw_deg = np.rad2deg(rotation[2])
    
    # Create figure with complex layout
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=[2, 2, 1], hspace=0.35, wspace=0.3)
    
    # === TOP ROW: Images ===
    if image1 is not None and image2 is not None:
        img1_draw = _prepare_image_for_drawing(image1)
        img2_draw = _prepare_image_for_drawing(image2)
        
        ax_img1 = fig.add_subplot(gs[0, 0])
        ax_img1.imshow(img1_draw)
        ax_img1.set_title('Image 1 (Reference)', fontsize=14, fontweight='bold')
        ax_img1.axis('off')
        
        ax_img2 = fig.add_subplot(gs[0, 1])
        ax_img2.imshow(img2_draw)
        ax_img2.set_title('Image 2 (Transformed)', fontsize=14, fontweight='bold')
        ax_img2.axis('off')
    
    # === MIDDLE LEFT: 3D Camera Pose ===
    ax_3d = fig.add_subplot(gs[1, 0], projection='3d')
    draw_3d_camera_poses(ax_3d, translation, rotation_matrix)
    
    # === MIDDLE RIGHT: Bar Charts ===
    ax_bars = fig.add_subplot(gs[1, 1])
    
    # Create bar chart data
    x_pos = np.arange(6)
    values = [
        translation[0], translation[1], translation[2],
        roll_deg, pitch_deg, yaw_deg
    ]
    labels = ['X\n(rel)', 'Y\n(rel)', 'Z\n(rel)', 'Roll\n(°)', 'Pitch\n(°)', 'Yaw\n(°)']
    colors_bars = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#F7DC6F']
    
    bars = ax_bars.bar(x_pos, values, color=colors_bars, alpha=0.7, edgecolor='black', linewidth=1.5)
    
    # Customize bar chart
    ax_bars.set_xticks(x_pos)
    ax_bars.set_xticklabels(labels, fontsize=11, fontweight='bold')
    ax_bars.set_ylabel('Value (relative scale / degrees)', fontsize=12, fontweight='bold')
    ax_bars.set_title('Translation (Relative Scale - NOT cm/m) & Rotation (Degrees)', fontsize=12, fontweight='bold')
    ax_bars.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax_bars.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels on bars with units
    # Translation values are relative (no physical unit), rotation is in degrees
    unit_labels = ['', '', '', '°', '°', '°']  # No unit suffix for translation (it's relative)
    for i, (bar, val, unit_label) in enumerate(zip(bars, values, unit_labels)):
        height = bar.get_height()
        label_text = f'{val:.2f}{unit_label}' if unit_label else f'{val:.2f}'
        ax_bars.text(bar.get_x() + bar.get_width()/2., height,
                    label_text,
                    ha='center', va='bottom' if height >= 0 else 'top',
                    fontsize=10, fontweight='bold')
    
    # Add separation line and labels
    ax_bars.axvline(x=2.5, color='gray', linestyle='--', linewidth=2, alpha=0.5)
    ax_bars.text(1, ax_bars.get_ylim()[1] * 0.9, 'Translation', 
                ha='center', fontsize=10, fontweight='bold', 
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax_bars.text(4, ax_bars.get_ylim()[1] * 0.9, 'Rotation', 
                ha='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
    
    # === BOTTOM ROW: Text Summary ===
    ax_text = fig.add_subplot(gs[2, :])
    ax_text.axis('off')
    
    text_lines = [
        "6 DoF Motion Estimation Result",
        "=" * 60,
        "",
        f"Translation (relative scale):  X={translation[0]:8.4f}  Y={translation[1]:8.4f}  Z={translation[2]:8.4f}",
        f"Rotation:  Roll={roll_deg:8.2f}°  Pitch={pitch_deg:8.2f}°  Yaw={yaw_deg:8.2f}°",
        "",
        f"Inliers: {result['num_inliers']}  |  Pose Inliers: {result.get('num_pose_inliers', 'N/A')}  |  "
        f"Confidence: {result.get('confidence', 0):.1%}  |  Success: {result['success']}",
        "",
        "IMPORTANT: Translation scale is UNKNOWN (not cm, m, or any physical unit).",
        "           Values are RELATIVE - direction is correct, but magnitude is ambiguous.",
        "           To get absolute scale (cm/m), you need: known object size, stereo, or IMU.",
        "",
        "Rotation values are in degrees (°) and are accurate."
    ]
    
    text = "\n".join(text_lines)
    ax_text.text(0.5, 0.5, text, fontsize=11, family='monospace',
                verticalalignment='center', horizontalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8, pad=1))
    
    # Add main title
    fig.suptitle('6 DoF Camera Motion Estimation - Complete Analysis', 
                fontsize=16, fontweight='bold', y=0.98)
    
    # Print to console
    logger.info("\n" + text)
    
    # Save and show
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        logger.info(f"Saved dashboard visualization to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def visualize_motion_result(
    result: Dict[str, Any],
    image1: Optional[np.ndarray] = None,
    image2: Optional[np.ndarray] = None,
    show: bool = True,
    save_path: Optional[str] = None
):
    """
    Visualize motion estimation result.
    Uses comprehensive dashboard when images are provided.
    
    Args:
        result: Motion estimation result dictionary
        image1: Optional first image for display
        image2: Optional second image for display
        show: Whether to display the result
        save_path: Optional path to save the visualization
    """
    # Use comprehensive dashboard if images are provided
    if image1 is not None and image2 is not None:
        visualize_motion_dashboard(result, image1, image2, show, save_path)
    else:
        # Text-only display
        translation = result['translation']
        rotation = result['rotation']
        
        # Convert rotation to degrees
        roll_deg = np.rad2deg(rotation[0])
        pitch_deg = np.rad2deg(rotation[1])
        yaw_deg = np.rad2deg(rotation[2])
        
        text_lines = [
            "6 DoF Motion Estimation Result",
            "=" * 40,
            "",
            "Translation (relative scale - NOT cm/m):",
            f"  X: {translation[0]:8.4f}",
            f"  Y: {translation[1]:8.4f}",
            f"  Z: {translation[2]:8.4f}",
            "",
            "Rotation:",
            f"  Roll:  {roll_deg:8.2f}°",
            f"  Pitch: {pitch_deg:8.2f}°",
            f"  Yaw:   {yaw_deg:8.2f}°",
            "",
            f"Number of inliers: {result['num_inliers']}",
            f"Pose inliers: {result.get('num_pose_inliers', 'N/A')}",
            f"Success: {result['success']}",
        ]
        
        if 'confidence' in result:
            text_lines.append(f"Confidence: {result['confidence']:.2%}")
        
        if result.get('scale_ambiguous', False):
            text_lines.extend([
                "",
                "⚠️  SCALE AMBIGUITY: Translation values are RELATIVE, not absolute.",
                "   They are NOT in cm, m, or any physical unit.",
                "   Direction is correct, but magnitude is unknown.",
                "   For absolute scale, need: known object size, stereo, or IMU."
            ])
        
        text = "\n".join(text_lines)
        
        # Print to console
        logger.info("\n" + text)
        
        # Create text-only figure
        if show or save_path:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.1, 0.5, text, fontsize=12, family='monospace',
                   verticalalignment='center')
            ax.axis('off')
            
            if save_path:
                plt.savefig(save_path, bbox_inches='tight', dpi=150)
                logger.info(f"Saved result visualization to: {save_path}")
            
            if show:
                plt.show()
            else:
                plt.close()


def create_results_summary(
    result: Dict[str, Any],
    output_path: Optional[str] = None
) -> str:
    """
    Create a text summary of motion estimation results.
    
    Args:
        result: Motion estimation result dictionary
        output_path: Optional path to save the summary text file
        
    Returns:
        Summary text string
    """
    translation = result['translation']
    rotation = result['rotation']
    
    summary = f"""
6 DoF Camera Motion Estimation Results
{'=' * 50}

Translation (RELATIVE SCALE - NOT cm/m):
  X: {translation[0]:10.6f}  (relative, scale unknown)
  Y: {translation[1]:10.6f}  (relative, scale unknown)
  Z: {translation[2]:10.6f}  (relative, scale unknown)

Rotation (radians):
  Roll:  {rotation[0]:10.6f} rad
  Pitch: {rotation[1]:10.6f} rad
  Yaw:   {rotation[2]:10.6f} rad

Rotation (degrees):
  Roll:  {np.rad2deg(rotation[0]):10.2f}°
  Pitch: {np.rad2deg(rotation[1]):10.2f}°
  Yaw:   {np.rad2deg(rotation[2]):10.2f}°

Statistics:
  Number of inliers: {result['num_inliers']}
  Pose inliers: {result.get('num_pose_inliers', 'N/A')}
  Success: {result['success']}
  Confidence: {result.get('confidence', 'N/A')}

⚠️  IMPORTANT: Translation values are RELATIVE, not absolute physical units.
   They are NOT in centimeters, meters, or any known unit.
   The direction of movement is correct, but the magnitude scale is unknown.
   
   To determine absolute scale (cm/m), you need:
   - Known object size in the scene
   - Stereo camera setup
   - Additional sensors (IMU, GPS, etc.)
   
   Rotation values are accurate and in degrees (°) or radians (rad).
"""
    
    if output_path:
        Path(output_path).write_text(summary, encoding='utf-8')
        logger.info(f"Saved results summary to: {output_path}")
    
    return summary


def _prepare_image_for_drawing(image: np.ndarray) -> np.ndarray:
    """
    Prepare image for drawing (convert to uint8 RGB if needed).
    
    Args:
        image: Input image
        
    Returns:
        Image ready for drawing operations
    """
    # Convert to RGB if grayscale
    if len(image.shape) == 2:
        img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        img = image.copy()
    
    # Convert to uint8 if needed
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
    
    return img


def visualize_results(
    result: Dict[str, Any],
    image1: Optional[np.ndarray] = None,
    image2: Optional[np.ndarray] = None,
    keypoints1: Optional[List[cv2.KeyPoint]] = None,
    keypoints2: Optional[List[cv2.KeyPoint]] = None,
    matches: Optional[List[cv2.DMatch]] = None,
    show: bool = True,
    save_dir: Optional[str] = None
):
    """
    Comprehensive visualization of motion estimation results.
    
    Args:
        result: Motion estimation result dictionary
        image1: First image
        image2: Second image
        keypoints1: Keypoints from first image
        keypoints2: Keypoints from second image
        matches: Feature matches
        show: Whether to display visualizations
        save_dir: Optional directory to save visualizations
    """
    save_dir_path = Path(save_dir) if save_dir else None
    if save_dir_path:
        save_dir_path.mkdir(parents=True, exist_ok=True)
    
    # Visualize motion result
    motion_save = str(save_dir_path / "motion_result.png") if save_dir_path else None
    visualize_motion_result(result, image1, image2, show=show, save_path=motion_save)
    
    # Visualize matches if available
    if all(x is not None for x in [image1, image2, keypoints1, keypoints2, matches]):
        matches_save = str(save_dir_path / "feature_matches.png") if save_dir_path else None
        draw_matches(
            image1, image2, keypoints1, keypoints2, matches,
            show=show, save_path=matches_save
        )
    
    # Create text summary
    if save_dir_path:
        summary_save = str(save_dir_path / "results_summary.txt")
        create_results_summary(result, summary_save)

