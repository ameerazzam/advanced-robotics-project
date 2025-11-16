"""
Visualization utilities for displaying matches and motion estimation results.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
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


def visualize_motion_result(
    result: Dict[str, Any],
    image1: Optional[np.ndarray] = None,
    image2: Optional[np.ndarray] = None,
    show: bool = True,
    save_path: Optional[str] = None
):
    """
    Visualize motion estimation result with text overlay.
    
    Args:
        result: Motion estimation result dictionary
        image1: Optional first image for display
        image2: Optional second image for display
        show: Whether to display the result
        save_path: Optional path to save the visualization
    """
    fig = plt.figure(figsize=(16, 10))
    
    # Display images if provided
    if image1 is not None and image2 is not None:
        img1_draw = _prepare_image_for_drawing(image1)
        img2_draw = _prepare_image_for_drawing(image2)
        
        # Create a grid with 2 rows: images on top, text below
        gs = fig.add_gridspec(2, 2, height_ratios=[3, 1], hspace=0.3)
        
        # Image 1
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(img1_draw)
        ax1.set_title("Image 1", fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        # Image 2
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(img2_draw)
        ax2.set_title("Image 2", fontsize=14, fontweight='bold')
        ax2.axis('off')
        
        # Add text box with results spanning both columns
        ax_text = fig.add_subplot(gs[1, :])
        ax_text.axis('off')
    
    # Create text summary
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
        "Translation (relative scale):",
        f"  X: {translation[0]:8.4f}",
        f"  Y: {translation[1]:8.4f}",
        f"  Z: {translation[2]:8.4f}",
        "",
        "Rotation (degrees):",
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
            "Note: Monocular vision has scale ambiguity.",
            "Translation magnitude is relative."
        ])
    
    text = "\n".join(text_lines)
    
    # Print to console
    logger.info("\n" + text)
    
    # Display text if showing
    if show or save_path:
        if image1 is not None and image2 is not None:
            # Display text on the figure with images
            ax_text.text(0.5, 0.5, text, fontsize=11, family='monospace',
                        verticalalignment='center', horizontalalignment='center',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        else:
            # Create text-only figure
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

Translation (relative scale):
  X: {translation[0]:10.6f}
  Y: {translation[1]:10.6f}
  Z: {translation[2]:10.6f}

Rotation (radians):
  Roll:  {rotation[0]:10.6f}
  Pitch: {rotation[1]:10.6f}
  Yaw:   {rotation[2]:10.6f}

Rotation (degrees):
  Roll:  {np.rad2deg(rotation[0]):10.2f}°
  Pitch: {np.rad2deg(rotation[1]):10.2f}°
  Yaw:   {np.rad2deg(rotation[2]):10.2f}°

Statistics:
  Number of inliers: {result['num_inliers']}
  Pose inliers: {result.get('num_pose_inliers', 'N/A')}
  Success: {result['success']}
  Confidence: {result.get('confidence', 'N/A')}

Note: Monocular vision has scale ambiguity.
      Translation magnitude is relative.
"""
    
    if output_path:
        Path(output_path).write_text(summary)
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

