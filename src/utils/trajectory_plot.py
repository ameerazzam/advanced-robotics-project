"""
Trajectory plotting module for 2D visualization of camera paths.

Produces a top-down view of the camera trajectory as a 2D polyline plot.

Coordinate Conventions:
----------------------
- OpenCV convention (default): Plot (X, Z) plane
  - X axis: right
  - Z axis: forward (plotted as vertical axis)
  - This is a top-down view looking from above (Y points down into screen)

- Robotics convention (--robotics_axes): Plot (X, Y) plane
  - X axis: forward (plotted as vertical axis)
  - Y axis: left (negated for intuitive left-right orientation)
  - This is a top-down view looking from above (Z points up out of screen)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from typing import List, Tuple, Optional
from pathlib import Path
import logging

from .logger import get_logger

logger = get_logger(__name__)


def plot_trajectory_2d(
    trajectory_points: List[Tuple[float, float, float]],
    robotics_axes: bool = False,
    title: str = "Camera Trajectory",
    save_path: Optional[str] = None,
    show: bool = False,
    figsize: Tuple[int, int] = (10, 8)
) -> Figure:
    """
    Create a 2D top-down plot of the camera trajectory.
    
    Args:
        trajectory_points: List of (x, y, z) camera center positions
        robotics_axes: If True, use robotics convention (X-forward, Y-left).
                      If False, use OpenCV convention (X-right, Z-forward).
        title: Plot title
        save_path: If provided, save plot to this path
        show: If True, display the plot
        figsize: Figure size in inches (width, height)
        
    Returns:
        matplotlib Figure object
        
    Plot conventions:
    - OpenCV (robotics_axes=False): 
        - Horizontal axis: X (right)
        - Vertical axis: Z (forward)
    - Robotics (robotics_axes=True):
        - Horizontal axis: -Y (right, since Y is left in robotics)
        - Vertical axis: X (forward)
    """
    if len(trajectory_points) < 1:
        logger.warning("No trajectory points to plot")
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No trajectory data", ha='center', va='center',
                transform=ax.transAxes, fontsize=14)
        return fig
    
    # Extract coordinates
    points = np.array(trajectory_points)
    x_coords = points[:, 0]
    y_coords = points[:, 1]
    z_coords = points[:, 2]
    
    # Select which coordinates to plot based on convention
    if robotics_axes:
        # Robotics convention: X-forward, Y-left, Z-up
        # Plot X (forward) vs -Y (right) for intuitive orientation
        # Vertical axis = X (forward direction)
        # Horizontal axis = -Y (right direction, since Y is left)
        plot_h = -y_coords  # Horizontal: -Y (right)
        plot_v = x_coords   # Vertical: X (forward)
        h_label = "Y (left) ← | → (right)"
        v_label = "X (forward) ↑"
        convention_text = "Robotics Convention: X-forward, Y-left, Z-up\nPlotting X vs -Y (top-down view)"
    else:
        # OpenCV convention: X-right, Y-down, Z-forward
        # Plot X (right) vs Z (forward)
        # Vertical axis = Z (forward direction)
        # Horizontal axis = X (right direction)
        plot_h = x_coords   # Horizontal: X (right)
        plot_v = z_coords   # Vertical: Z (forward)
        h_label = "← (left) | X (right) →"
        v_label = "↑ Z (forward)"
        convention_text = "OpenCV Convention: X-right, Y-down, Z-forward\nPlotting X vs Z (top-down view)"
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot trajectory as polyline
    ax.plot(plot_h, plot_v, 'b-', linewidth=1.5, label='Trajectory', zorder=2)
    
    # Mark start position (green dot)
    ax.scatter(plot_h[0], plot_v[0], c='green', s=150, marker='o', 
               label='Start', zorder=3, edgecolors='darkgreen', linewidths=2)
    
    # Mark end position (red dot)
    ax.scatter(plot_h[-1], plot_v[-1], c='red', s=150, marker='o',
               label='End', zorder=3, edgecolors='darkred', linewidths=2)
    
    # Add intermediate points (smaller, semi-transparent)
    if len(trajectory_points) > 2:
        ax.scatter(plot_h[1:-1], plot_v[1:-1], c='blue', s=20, alpha=0.5, 
                   zorder=1)
    
    # Configure axes
    ax.set_xlabel(h_label, fontsize=12)
    ax.set_ylabel(v_label, fontsize=12)
    ax.set_title(f"{title}\n({convention_text})", fontsize=12)
    
    # Equal aspect ratio for proper distance representation
    ax.set_aspect('equal', adjustable='datalim')
    
    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Add legend
    ax.legend(loc='best', fontsize=10)
    
    # Add origin marker
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    ax.axvline(x=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    
    # Compute and display path statistics
    total_distance = compute_path_length(trajectory_points, robotics_axes)
    displacement = np.sqrt(plot_h[-1]**2 + plot_v[-1]**2)
    
    stats_text = (
        f"Points: {len(trajectory_points)}\n"
        f"Path length: {total_distance:.2f} units\n"
        f"Displacement: {displacement:.2f} units"
    )
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved trajectory plot to {save_path}")
    
    # Show if requested
    if show:
        plt.show()
    
    return fig


def plot_trajectory_xyz_timeseries(
    trajectory_data: List[dict],
    robotics_axes: bool = False,
    title: str = "Position vs Frame",
    save_path: Optional[str] = None,
    show: bool = False,
    figsize: Tuple[int, int] = (12, 8)
) -> Figure:
    """
    Plot X, Y, Z coordinates over time (frames).
    
    Args:
        trajectory_data: List of dicts with 'frame_index', 'x', 'y', 'z', 'success'
        robotics_axes: If True, use robotics convention labels
        title: Plot title
        save_path: If provided, save plot to this path
        show: If True, display the plot
        figsize: Figure size in inches
        
    Returns:
        matplotlib Figure object
    """
    if len(trajectory_data) < 1:
        logger.warning("No trajectory data to plot")
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No trajectory data", ha='center', va='center',
                transform=ax.transAxes, fontsize=14)
        return fig
    
    # Extract data
    frames = [d['frame_index'] for d in trajectory_data]
    x_coords = [d['x'] for d in trajectory_data]
    y_coords = [d['y'] for d in trajectory_data]
    z_coords = [d['z'] for d in trajectory_data]
    success = [d['success'] for d in trajectory_data]
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    
    # Axis labels based on convention
    if robotics_axes:
        labels = ['X (forward)', 'Y (left)', 'Z (up)']
        convention = "Robotics"
    else:
        labels = ['X (right)', 'Y (down)', 'Z (forward)']
        convention = "OpenCV"
    
    coords = [x_coords, y_coords, z_coords]
    colors = ['#e74c3c', '#27ae60', '#3498db']  # Red, Green, Blue
    
    for ax, coord, label, color in zip(axes, coords, labels, colors):
        # Plot successful points as line
        ax.plot(frames, coord, '-', color=color, linewidth=1.5, alpha=0.8)
        ax.scatter(frames, coord, c=color, s=10, alpha=0.5)
        
        # Mark failed frames with red X
        for i, (f, c, s) in enumerate(zip(frames, coord, success)):
            if s == 0:
                ax.scatter(f, c, marker='x', c='red', s=50, zorder=5)
        
        ax.set_ylabel(label, fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    
    axes[-1].set_xlabel('Frame Index', fontsize=11)
    axes[0].set_title(f"{title}\n({convention} Convention)", fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved XYZ timeseries plot to {save_path}")
    
    if show:
        plt.show()
    
    return fig


def plot_trajectory_combined(
    trajectory_data: List[dict],
    robotics_axes: bool = False,
    title: str = "Camera Trajectory Analysis",
    save_path: Optional[str] = None,
    show: bool = False,
    figsize: Tuple[int, int] = (16, 10)
) -> Figure:
    """
    Create a combined plot with 2D trajectory and X,Y,Z time series.
    
    Args:
        trajectory_data: List of dicts with 'frame_index', 'x', 'y', 'z', 'success'
        robotics_axes: If True, use robotics convention
        title: Plot title
        save_path: If provided, save plot to this path
        show: If True, display the plot
        figsize: Figure size in inches
        
    Returns:
        matplotlib Figure object
    """
    if len(trajectory_data) < 1:
        logger.warning("No trajectory data to plot")
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No trajectory data", ha='center', va='center',
                transform=ax.transAxes, fontsize=14)
        return fig
    
    # Extract data
    frames = np.array([d['frame_index'] for d in trajectory_data])
    x_coords = np.array([d['x'] for d in trajectory_data])
    y_coords = np.array([d['y'] for d in trajectory_data])
    z_coords = np.array([d['z'] for d in trajectory_data])
    success = np.array([d['success'] for d in trajectory_data])
    
    # Filter successful points for trajectory
    successful_mask = success == 1
    num_success = np.sum(successful_mask)
    num_failed = len(success) - num_success
    
    # Create figure with grid layout
    fig = plt.figure(figsize=figsize)
    
    # Left side: 2D trajectory (takes up 1/2 width)
    ax_traj = fig.add_subplot(1, 2, 1)
    
    # Right side: 3 time series stacked
    ax_x = fig.add_subplot(3, 2, 2)
    ax_y = fig.add_subplot(3, 2, 4, sharex=ax_x)
    ax_z = fig.add_subplot(3, 2, 6, sharex=ax_x)
    
    # === 2D Trajectory Plot ===
    # OpenCV convention: X-right, Y-down, Z-forward
    # We plot X (horizontal) vs -Y (vertical) for intuitive top-down view
    # This way: right=+X, up=+(-Y), forward=into screen
    
    if robotics_axes:
        # Robotics: X-forward, Y-left, Z-up
        # Plot -Y (horizontal=right) vs X (vertical=forward)
        plot_h = -y_coords[successful_mask]  # -Y = right
        plot_v = x_coords[successful_mask]   # X = forward
        h_label = "← Left | Right →"
        v_label = "↑ Forward"
        x_motion_meaning = "+X = moved FORWARD"
        y_motion_meaning = "+Y = moved LEFT (so -Y = RIGHT)"
        z_motion_meaning = "+Z = moved UP"
        convention = "Robotics (X=fwd, Y=left, Z=up)"
    else:
        # OpenCV: X-right, Y-down, Z-forward
        # Plot X (horizontal=right) vs -Y (vertical=up, since Y is down)
        plot_h = x_coords[successful_mask]    # X = right
        plot_v = -y_coords[successful_mask]   # -Y = up (since Y points down)
        h_label = "← Left | Right →"
        v_label = "↑ Up"
        x_motion_meaning = "+X = moved RIGHT"
        y_motion_meaning = "+Y = moved DOWN (so -Y = UP)"
        z_motion_meaning = "+Z = moved FORWARD"
        convention = "OpenCV (X=right, Y=down, Z=fwd)"
    
    if len(plot_h) > 0:
        ax_traj.plot(plot_h, plot_v, 'b-', linewidth=1.5, label='Path', zorder=2)
        ax_traj.scatter(plot_h[0], plot_v[0], c='green', s=200, marker='o', 
                       label='Start', zorder=3, edgecolors='darkgreen', linewidths=2)
        ax_traj.scatter(plot_h[-1], plot_v[-1], c='red', s=200, marker='o',
                       label='End', zorder=3, edgecolors='darkred', linewidths=2)
        if len(plot_h) > 2:
            ax_traj.scatter(plot_h[1:-1], plot_v[1:-1], c='blue', s=20, alpha=0.5, zorder=1)
        
        # Add arrows to show direction
        for i in range(0, len(plot_h)-1, max(1, len(plot_h)//10)):
            dx = plot_h[min(i+1, len(plot_h)-1)] - plot_h[i]
            dy = plot_v[min(i+1, len(plot_v)-1)] - plot_v[i]
            if abs(dx) > 0.01 or abs(dy) > 0.01:
                ax_traj.annotate('', xy=(plot_h[i]+dx*0.5, plot_v[i]+dy*0.5),
                               xytext=(plot_h[i], plot_v[i]),
                               arrowprops=dict(arrowstyle='->', color='blue', alpha=0.5))
    
    ax_traj.set_xlabel(h_label, fontsize=12, fontweight='bold')
    ax_traj.set_ylabel(v_label, fontsize=12, fontweight='bold')
    ax_traj.set_title(f"2D Top-Down View\n{convention}", fontsize=11)
    ax_traj.set_aspect('equal', adjustable='datalim')
    ax_traj.grid(True, alpha=0.3, linestyle='--')
    ax_traj.legend(loc='upper left', fontsize=9)
    ax_traj.axhline(y=0, color='gray', linestyle='-', linewidth=1, alpha=0.7)
    ax_traj.axvline(x=0, color='gray', linestyle='-', linewidth=1, alpha=0.7)
    
    # Add stats box
    if len(plot_h) > 0:
        total_dist_h = np.sum(np.abs(np.diff(plot_h)))
        total_dist_v = np.sum(np.abs(np.diff(plot_v)))
        stats_text = (
            f"Successful: {num_success}/{len(success)}\n"
            f"Final pos: ({plot_h[-1]:.1f}, {plot_v[-1]:.1f})\n"
            f"Total H movement: {total_dist_h:.1f}\n"
            f"Total V movement: {total_dist_v:.1f}"
        )
        ax_traj.text(0.98, 0.98, stats_text, transform=ax_traj.transAxes, fontsize=8,
                    verticalalignment='top', horizontalalignment='right',
                    fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # === Time Series Plots with clear labels ===
    labels_with_meaning = [
        (f'X: {x_motion_meaning}', '#e74c3c'),
        (f'Y: {y_motion_meaning}', '#27ae60'),
        (f'Z: {z_motion_meaning}', '#3498db')
    ]
    coords_list = [x_coords, y_coords, z_coords]
    axes_list = [ax_x, ax_y, ax_z]
    
    for ax, coord, (label, color) in zip(axes_list, coords_list, labels_with_meaning):
        # Plot all points as line
        ax.plot(frames, coord, '-', color=color, linewidth=1.2, alpha=0.8)
        
        # Highlight successful points
        ax.scatter(frames[successful_mask], coord[successful_mask], 
                   c=color, s=12, alpha=0.7, zorder=3)
        
        # Mark failed frames with small gray dots
        failed_mask = ~successful_mask
        if np.any(failed_mask):
            ax.scatter(frames[failed_mask], coord[failed_mask], 
                      c='gray', s=5, alpha=0.3, zorder=1)
        
        ax.set_ylabel(label, fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=1, alpha=0.5)
        
        # Add min/max labels
        if np.any(successful_mask):
            valid_coords = coord[successful_mask]
            ax.axhline(y=np.min(valid_coords), color=color, linestyle=':', alpha=0.3)
            ax.axhline(y=np.max(valid_coords), color=color, linestyle=':', alpha=0.3)
    
    ax_z.set_xlabel('Frame Index', fontsize=10)
    ax_x.set_title(f'Position vs Time (Failed: {num_failed} frames)', fontsize=11)
    
    # Hide x-axis labels for upper plots
    plt.setp(ax_x.get_xticklabels(), visible=False)
    plt.setp(ax_y.get_xticklabels(), visible=False)
    
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved combined trajectory plot to {save_path}")
    
    if show:
        plt.show()
    
    return fig


def plot_trajectory_full(
    trajectory_data: List[dict],
    robotics_axes: bool = False,
    title: str = "Camera 6DOF Trajectory Analysis",
    save_path: Optional[str] = None,
    show: bool = False,
    figsize: Tuple[int, int] = (16, 12),
    keyframe_segments: bool = True,
    show_all_points: bool = True
) -> Figure:
    """
    Create a professional trajectory visualization matching ArUco-style output.
    
    Layout (2x2 grid like ArUco tracker):
    - Top left: 3D Trajectory with direction indicators
    - Top right: Position vs Frame (X, Y, Z)
    - Bottom left: Top-Down View (XY or appropriate plane)
    - Bottom right: Side View or Statistics
    
    Args:
        trajectory_data: List of dicts with 'frame_index', 'x', 'y', 'z', 'success'
        robotics_axes: If True, use robotics convention
        title: Plot title
        save_path: If provided, save plot to this path
        show: If True, display the plot
        figsize: Figure size in inches
        keyframe_segments: If True, draw straight lines between keyframes only
                          (more accurate representation of discrete estimates).
                          If False, draw continuous line through all points.
        show_all_points: If True, show all trajectory points as small dots
                        (even when keyframe_segments=True)
        
    Returns:
        matplotlib Figure object
    """
    if len(trajectory_data) < 1:
        logger.warning("No trajectory data to plot")
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No trajectory data", ha='center', va='center',
                transform=ax.transAxes, fontsize=14)
        return fig
    
    # Extract data
    frames = np.array([d['frame_index'] for d in trajectory_data])
    x_coords = np.array([d['x'] for d in trajectory_data])
    y_coords = np.array([d['y'] for d in trajectory_data])
    z_coords = np.array([d['z'] for d in trajectory_data])
    success = np.array([d['success'] for d in trajectory_data])
    
    # Extract keyframe info (if available)
    is_keyframe = np.array([d.get('is_keyframe', False) for d in trajectory_data])
    
    # Filter successful points
    successful_mask = success == 1
    num_success = np.sum(successful_mask)
    num_failed = len(success) - num_success
    
    x_success = x_coords[successful_mask]
    y_success = y_coords[successful_mask]
    z_success = z_coords[successful_mask]
    frames_success = frames[successful_mask]
    is_keyframe_success = is_keyframe[successful_mask]
    
    if len(x_success) == 0:
        logger.warning("No successful trajectory points to plot")
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, f"No successful poses\n({num_failed} failed)", 
                ha='center', va='center', transform=ax.transAxes, fontsize=14)
        return fig
    
    # Define conventions
    if robotics_axes:
        convention = "Robotics"
        x_label = "X (Forward)"
        y_label = "Y (Left)"
        z_label = "Z (Up)"
    else:
        convention = "OpenCV"
        x_label = "X (Right)"
        y_label = "Y (Down)"  
        z_label = "Z (Forward)"
    
    # Calculate statistics
    total_distance = 0.0
    if len(x_success) > 1:
        distances = np.sqrt(np.diff(x_success)**2 + np.diff(y_success)**2 + np.diff(z_success)**2)
        total_distance = np.sum(distances)
    
    # Create figure with 2x2 layout (like ArUco)
    fig = plt.figure(figsize=figsize)
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    # =========================================================================
    # TOP LEFT: 3D Trajectory with Direction Arrows
    # =========================================================================
    ax1 = fig.add_subplot(2, 2, 1, projection='3d')
    
    # Get keyframe indices for segment-based plotting
    keyframe_indices = np.where(is_keyframe_success)[0] if np.any(is_keyframe_success) else np.array([])
    
    # If no explicit keyframes, create synthetic keyframes at regular intervals
    if len(keyframe_indices) < 2:
        # Create keyframes every N points for segment visualization
        segment_interval = max(1, len(x_success) // 20)  # ~20 segments
        keyframe_indices = np.arange(0, len(x_success), segment_interval)
        if keyframe_indices[-1] != len(x_success) - 1:
            keyframe_indices = np.append(keyframe_indices, len(x_success) - 1)
    
    # Extract keyframe positions
    x_keyframes = x_success[keyframe_indices]
    y_keyframes = y_success[keyframe_indices]
    z_keyframes = z_success[keyframe_indices]
    
    if keyframe_segments:
        # Draw straight line segments between keyframes (accurate discrete representation)
        ax1.plot(x_keyframes, y_keyframes, z_keyframes, 'b-', linewidth=2.5, 
                 label='Keyframe Segments', alpha=0.9, zorder=3)
        
        # Show all points as faint trail (optional)
        if show_all_points and len(x_success) > len(x_keyframes):
            ax1.plot(x_success, y_success, z_success, 'c-', linewidth=0.8, 
                     alpha=0.3, label='All Points', zorder=1)
            ax1.scatter(x_success, y_success, z_success, c='cyan', s=5, 
                       alpha=0.2, zorder=1)
    else:
        # Traditional continuous path through all points
        ax1.plot(x_success, y_success, z_success, 'b-', linewidth=2, 
                 label='Camera Path', alpha=0.7)
    
    # Mark keyframes with distinct markers
    ax1.scatter(x_keyframes, y_keyframes, z_keyframes,
               c='orange', s=120, marker='D', label='Keyframes',
               edgecolors='black', linewidths=1.5, zorder=6)
    
    # Start and end markers
    ax1.scatter(x_success[0], y_success[0], z_success[0],
               c='green', s=150, marker='o', label='Start', 
               edgecolors='black', linewidths=2, zorder=5)
    ax1.scatter(x_success[-1], y_success[-1], z_success[-1],
               c='red', s=150, marker='X', label='End',
               edgecolors='black', linewidths=2, zorder=5)
    
    # Draw direction arrows along path (like ArUco orientation vectors)
    step = max(1, len(x_success) // 15)
    for i in range(0, len(x_success) - 1, step):
        # Direction vector from point i to i+1
        dx = x_success[min(i+step, len(x_success)-1)] - x_success[i]
        dy = y_success[min(i+step, len(y_success)-1)] - y_success[i]
        dz = z_success[min(i+step, len(z_success)-1)] - z_success[i]
        
        # Normalize and scale
        length = np.sqrt(dx**2 + dy**2 + dz**2)
        if length > 0.01:
            scale = 0.3  # Arrow length scale
            ax1.quiver(x_success[i], y_success[i], z_success[i],
                      dx/length*scale, dy/length*scale, dz/length*scale,
                      color='red', arrow_length_ratio=0.3, linewidth=1.5, alpha=0.8)
    
    ax1.set_xlabel(x_label, fontweight='bold')
    ax1.set_ylabel(y_label, fontweight='bold')
    ax1.set_zlabel(z_label, fontweight='bold')
    ax1.set_title('3D Trajectory with Direction', fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Set equal aspect ratio
    max_range = max(
        x_success.max() - x_success.min(),
        y_success.max() - y_success.min(),
        z_success.max() - z_success.min()
    ) / 2.0
    if max_range > 0:
        mid_x = (x_success.max() + x_success.min()) / 2
        mid_y = (y_success.max() + y_success.min()) / 2
        mid_z = (z_success.max() + z_success.min()) / 2
        ax1.set_xlim(mid_x - max_range * 1.1, mid_x + max_range * 1.1)
        ax1.set_ylim(mid_y - max_range * 1.1, mid_y + max_range * 1.1)
        ax1.set_zlim(mid_z - max_range * 1.1, mid_z + max_range * 1.1)
    
    # =========================================================================
    # TOP RIGHT: Position vs Frame (like ArUco's Position vs Time)
    # =========================================================================
    ax2 = fig.add_subplot(2, 2, 2)
    
    ax2.plot(frames_success, x_success, 'r-', label=x_label, linewidth=2)
    ax2.plot(frames_success, y_success, 'g-', label=y_label, linewidth=2)
    ax2.plot(frames_success, z_success, 'b-', label=z_label, linewidth=2)
    
    ax2.set_xlabel('Frame Number', fontweight='bold')
    ax2.set_ylabel('Position (arbitrary units)', fontweight='bold')
    ax2.set_title('Position vs Frame', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # =========================================================================
    # BOTTOM LEFT: Top-Down View (XY Plane for OpenCV = Right vs Forward motion)
    # =========================================================================
    ax3 = fig.add_subplot(2, 2, 3)
    
    # For OpenCV: plot X (right) vs Z (forward) - this is the "top-down" view
    # For Robotics: plot X (forward) vs -Y (right)
    if robotics_axes:
        plot_x = -y_success  # -Y = right in robotics
        plot_y = x_success   # X = forward in robotics
        ax3_xlabel = "← Left | Right → (units)"
        ax3_ylabel = "↑ Forward (units)"
        plot_x_keyframes = -y_keyframes
        plot_y_keyframes = x_keyframes
    else:
        plot_x = x_success   # X = right in OpenCV
        plot_y = z_success   # Z = forward in OpenCV
        ax3_xlabel = "← Left | Right → (units)"
        ax3_ylabel = "↑ Forward (units)"
        plot_x_keyframes = x_keyframes
        plot_y_keyframes = z_keyframes
    
    if keyframe_segments:
        # Draw straight line segments between keyframes
        ax3.plot(plot_x_keyframes, plot_y_keyframes, 'b-', linewidth=2.5, 
                 alpha=0.9, zorder=3, label='Keyframe Segments')
        
        # Show all points as faint trail
        if show_all_points and len(plot_x) > len(plot_x_keyframes):
            ax3.plot(plot_x, plot_y, 'c-', linewidth=0.8, alpha=0.3, zorder=1)
            ax3.scatter(plot_x, plot_y, c='cyan', s=5, alpha=0.2, zorder=1)
    else:
        ax3.plot(plot_x, plot_y, 'b-', linewidth=2, alpha=0.7)
    
    # Mark keyframes with distinct markers
    ax3.scatter(plot_x_keyframes, plot_y_keyframes,
               c='orange', s=100, marker='D', label='Keyframes',
               edgecolors='black', linewidths=1.5, zorder=6)
    
    ax3.scatter(plot_x[0], plot_y[0], c='green', s=150, marker='o', 
               label='Start', edgecolors='black', linewidths=2, zorder=5)
    ax3.scatter(plot_x[-1], plot_y[-1], c='red', s=150, marker='X',
               label='End', edgecolors='black', linewidths=2, zorder=5)
    
    ax3.set_xlabel(ax3_xlabel, fontweight='bold')
    ax3.set_ylabel(ax3_ylabel, fontweight='bold')
    ax3.set_title('Top-Down View (Horizontal Plane)', fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.axis('equal')
    
    # =========================================================================
    # BOTTOM RIGHT: Side View (Left/Right vs Up/Down)
    # =========================================================================
    ax4 = fig.add_subplot(2, 2, 4)
    
    # For OpenCV: plot X (right) vs -Y (up, since Y points down)
    # For Robotics: plot -Y (right) vs Z (up)
    if robotics_axes:
        side_x = -y_success  # -Y = right
        side_y = z_success   # Z = up
        side_x_keyframes = -y_keyframes
        side_y_keyframes = z_keyframes
    else:
        side_x = x_success   # X = right
        side_y = -y_success  # -Y = up (since Y points down)
        side_x_keyframes = x_keyframes
        side_y_keyframes = -y_keyframes
    
    if keyframe_segments:
        # Draw straight line segments between keyframes
        ax4.plot(side_x_keyframes, side_y_keyframes, 'b-', linewidth=2.5, 
                 alpha=0.9, zorder=3, label='Keyframe Segments')
        
        # Show all points as faint trail
        if show_all_points and len(side_x) > len(side_x_keyframes):
            ax4.plot(side_x, side_y, 'c-', linewidth=0.8, alpha=0.3, zorder=1)
            ax4.scatter(side_x, side_y, c='cyan', s=5, alpha=0.2, zorder=1)
    else:
        ax4.plot(side_x, side_y, 'b-', linewidth=2, alpha=0.7)
    
    # Mark keyframes with distinct markers
    ax4.scatter(side_x_keyframes, side_y_keyframes,
               c='orange', s=100, marker='D', label='Keyframes',
               edgecolors='black', linewidths=1.5, zorder=6)
    
    ax4.scatter(side_x[0], side_y[0], c='green', s=150, marker='o',
               label='Start', edgecolors='black', linewidths=2, zorder=5)
    ax4.scatter(side_x[-1], side_y[-1], c='red', s=150, marker='X',
               label='End', edgecolors='black', linewidths=2, zorder=5)
    
    ax4.set_xlabel("← Left | Right → (units)", fontweight='bold')
    ax4.set_ylabel("↑ Up | Down ↓ (units)", fontweight='bold')
    ax4.set_title('Front View (Left/Right vs Up/Down)', fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.axis('equal')
    
    # =========================================================================
    # Add Statistics Text Box
    # =========================================================================
    
    # Calculate keyframe segment distance (straight line between keyframes)
    keyframe_distance = 0.0
    if len(x_keyframes) > 1:
        kf_distances = np.sqrt(
            np.diff(x_keyframes)**2 + 
            np.diff(y_keyframes)**2 + 
            np.diff(z_keyframes)**2
        )
        keyframe_distance = np.sum(kf_distances)
    
    plot_mode = "Keyframe Segments" if keyframe_segments else "Continuous"
    
    stats_text = (
        f"STATISTICS\n"
        f"{'─'*20}\n"
        f"Successful: {num_success}/{len(success)} ({100*num_success/len(success):.0f}%)\n"
        f"Failed: {num_failed}\n"
        f"Keyframes: {len(keyframe_indices)}\n"
        f"{'─'*20}\n"
        f"Position Range:\n"
        f"  X: {x_success.min():.2f} to {x_success.max():.2f}\n"
        f"  Y: {y_success.min():.2f} to {y_success.max():.2f}\n"
        f"  Z: {z_success.min():.2f} to {z_success.max():.2f}\n"
        f"{'─'*20}\n"
        f"Keyframe distance: {keyframe_distance:.2f} units\n"
        f"All-points distance: {total_distance:.2f} units\n"
        f"{'─'*20}\n"
        f"Plot mode: {plot_mode}\n"
        f"Convention: {convention}"
    )
    
    # Add text box to figure
    fig.text(0.02, 0.02, stats_text, fontsize=9, fontfamily='monospace',
             verticalalignment='bottom',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout(rect=[0.15, 0.05, 1, 0.95])
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved trajectory plot to {save_path}")
    
    if show:
        plt.show()
    
    return fig


def plot_movement_directions(
    trajectory_data: List[dict],
    robotics_axes: bool = False,
    title: str = "Movement Direction Analysis",
    save_path: Optional[str] = None,
    show: bool = False,
    figsize: Tuple[int, int] = (16, 10)
) -> Figure:
    """
    Plot movement direction (delta) per keyframe for debugging.
    
    Shows three subplots:
    - Forward/Backward movement over time
    - Left/Right movement over time  
    - Up/Down movement over time
    
    This makes it easy to see WHERE the trajectory estimation went wrong.
    
    Args:
        trajectory_data: List of dicts with 'frame_index', 'x', 'y', 'z', 'success', 'is_keyframe'
        robotics_axes: If True, use robotics convention
        title: Plot title
        save_path: If provided, save plot to this path
        show: If True, display the plot
        figsize: Figure size in inches
        
    Returns:
        matplotlib Figure object
    """
    if len(trajectory_data) < 2:
        logger.warning("Not enough trajectory data for direction plot")
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "Not enough data", ha='center', va='center',
                transform=ax.transAxes, fontsize=14)
        return fig
    
    # Extract data
    frames = np.array([d['frame_index'] for d in trajectory_data])
    x_coords = np.array([d['x'] for d in trajectory_data])
    y_coords = np.array([d['y'] for d in trajectory_data])
    z_coords = np.array([d['z'] for d in trajectory_data])
    success = np.array([d['success'] for d in trajectory_data])
    is_keyframe = np.array([d.get('is_keyframe', False) for d in trajectory_data])
    
    # Compute deltas (movement between consecutive points)
    dx = np.diff(x_coords)
    dy = np.diff(y_coords)
    dz = np.diff(z_coords)
    delta_frames = frames[1:]  # Frame index for each delta
    
    # Get keyframe indices for highlighting
    keyframe_indices = np.where(is_keyframe[1:])[0]  # Offset by 1 for diff
    
    # Define direction labels based on convention
    if robotics_axes:
        # Robotics: X=forward, Y=left, Z=up
        forward_backward = dx      # +X = forward
        left_right = -dy           # -Y = right (Y is left)
        up_down = dz               # +Z = up
        fb_label = "Forward (+) / Backward (-)"
        lr_label = "Right (+) / Left (-)"
        ud_label = "Up (+) / Down (-)"
        convention = "Robotics (X=fwd, Y=left, Z=up)"
    else:
        # OpenCV: X=right, Y=down, Z=forward
        forward_backward = dz      # +Z = forward
        left_right = dx            # +X = right
        up_down = -dy              # -Y = up (Y is down)
        fb_label = "Forward (+) / Backward (-)"
        lr_label = "Right (+) / Left (-)"
        ud_label = "Up (+) / Down (-)"
        convention = "OpenCV (X=right, Y=down, Z=fwd)"
    
    # Create figure with 4 subplots
    fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)
    
    # Color setup
    colors = {
        'forward': '#2ecc71',   # Green for forward
        'backward': '#e74c3c',  # Red for backward
        'right': '#3498db',     # Blue for right
        'left': '#9b59b6',      # Purple for left
        'up': '#f39c12',        # Orange for up
        'down': '#1abc9c',      # Teal for down
    }
    
    # =========================================================================
    # SUBPLOT 1: Forward/Backward Movement
    # =========================================================================
    ax1 = axes[0]
    
    # Create bar colors based on direction
    fb_colors = [colors['forward'] if v >= 0 else colors['backward'] for v in forward_backward]
    
    ax1.bar(delta_frames, forward_backward, color=fb_colors, alpha=0.7, width=1.0, edgecolor='none')
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=1)
    
    # Mark keyframes
    if len(keyframe_indices) > 0:
        kf_frames = delta_frames[keyframe_indices]
        kf_values = forward_backward[keyframe_indices]
        ax1.scatter(kf_frames, kf_values, c='black', s=50, marker='|', zorder=5, label='Keyframes')
        
        # Add vertical lines at keyframes
        for kf in kf_frames:
            ax1.axvline(x=kf, color='gray', linestyle='--', alpha=0.3, linewidth=0.5)
    
    ax1.set_ylabel(fb_label, fontsize=10, fontweight='bold')
    ax1.set_title(f'{title}\n{convention}', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.legend(loc='upper right')
    
    # Add cumulative line
    ax1_twin = ax1.twinx()
    cumsum_fb = np.cumsum(forward_backward)
    ax1_twin.plot(delta_frames, cumsum_fb, 'k-', linewidth=2, alpha=0.5, label='Cumulative')
    ax1_twin.set_ylabel('Cumulative', fontsize=9, alpha=0.7)
    
    # =========================================================================
    # SUBPLOT 2: Left/Right Movement
    # =========================================================================
    ax2 = axes[1]
    
    lr_colors = [colors['right'] if v >= 0 else colors['left'] for v in left_right]
    
    ax2.bar(delta_frames, left_right, color=lr_colors, alpha=0.7, width=1.0, edgecolor='none')
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
    
    # Mark keyframes
    if len(keyframe_indices) > 0:
        kf_values = left_right[keyframe_indices]
        ax2.scatter(kf_frames, kf_values, c='black', s=50, marker='|', zorder=5)
        for kf in kf_frames:
            ax2.axvline(x=kf, color='gray', linestyle='--', alpha=0.3, linewidth=0.5)
    
    ax2.set_ylabel(lr_label, fontsize=10, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Cumulative
    ax2_twin = ax2.twinx()
    cumsum_lr = np.cumsum(left_right)
    ax2_twin.plot(delta_frames, cumsum_lr, 'k-', linewidth=2, alpha=0.5)
    ax2_twin.set_ylabel('Cumulative', fontsize=9, alpha=0.7)
    
    # =========================================================================
    # SUBPLOT 3: Up/Down Movement
    # =========================================================================
    ax3 = axes[2]
    
    ud_colors = [colors['up'] if v >= 0 else colors['down'] for v in up_down]
    
    ax3.bar(delta_frames, up_down, color=ud_colors, alpha=0.7, width=1.0, edgecolor='none')
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=1)
    
    # Mark keyframes
    if len(keyframe_indices) > 0:
        kf_values = up_down[keyframe_indices]
        ax3.scatter(kf_frames, kf_values, c='black', s=50, marker='|', zorder=5)
        for kf in kf_frames:
            ax3.axvline(x=kf, color='gray', linestyle='--', alpha=0.3, linewidth=0.5)
    
    ax3.set_ylabel(ud_label, fontsize=10, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Cumulative
    ax3_twin = ax3.twinx()
    cumsum_ud = np.cumsum(up_down)
    ax3_twin.plot(delta_frames, cumsum_ud, 'k-', linewidth=2, alpha=0.5)
    ax3_twin.set_ylabel('Cumulative', fontsize=9, alpha=0.7)
    
    # =========================================================================
    # SUBPLOT 4: Movement Magnitude (total movement per frame)
    # =========================================================================
    ax4 = axes[3]
    
    magnitude = np.sqrt(dx**2 + dy**2 + dz**2)
    
    ax4.fill_between(delta_frames, 0, magnitude, alpha=0.5, color='#34495e')
    ax4.plot(delta_frames, magnitude, color='#2c3e50', linewidth=1)
    
    # Mark keyframes
    if len(keyframe_indices) > 0:
        kf_values = magnitude[keyframe_indices]
        ax4.scatter(kf_frames, kf_values, c='red', s=80, marker='v', zorder=5, label='Keyframes')
        for kf in kf_frames:
            ax4.axvline(x=kf, color='gray', linestyle='--', alpha=0.3, linewidth=0.5)
    
    ax4.set_ylabel('Movement Magnitude', fontsize=10, fontweight='bold')
    ax4.set_xlabel('Frame Number', fontsize=11, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.legend(loc='upper right')
    
    # =========================================================================
    # Add Statistics Box
    # =========================================================================
    total_forward = np.sum(forward_backward[forward_backward > 0])
    total_backward = np.abs(np.sum(forward_backward[forward_backward < 0]))
    total_right = np.sum(left_right[left_right > 0])
    total_left = np.abs(np.sum(left_right[left_right < 0]))
    total_up = np.sum(up_down[up_down > 0])
    total_down = np.abs(np.sum(up_down[up_down < 0]))
    
    stats_text = (
        f"MOVEMENT SUMMARY\n"
        f"{'─'*25}\n"
        f"Forward:  {total_forward:>8.2f}\n"
        f"Backward: {total_backward:>8.2f}\n"
        f"Net F/B:  {total_forward - total_backward:>+8.2f}\n"
        f"{'─'*25}\n"
        f"Right:    {total_right:>8.2f}\n"
        f"Left:     {total_left:>8.2f}\n"
        f"Net R/L:  {total_right - total_left:>+8.2f}\n"
        f"{'─'*25}\n"
        f"Up:       {total_up:>8.2f}\n"
        f"Down:     {total_down:>8.2f}\n"
        f"Net U/D:  {total_up - total_down:>+8.2f}\n"
        f"{'─'*25}\n"
        f"Keyframes: {len(keyframe_indices)}"
    )
    
    fig.text(0.02, 0.5, stats_text, fontsize=9, fontfamily='monospace',
             verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))
    
    plt.tight_layout(rect=[0.12, 0, 1, 1])
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved movement direction plot to {save_path}")
    
    if show:
        plt.show()
    
    return fig


def plot_keyframe_movements(
    trajectory_data: List[dict],
    robotics_axes: bool = False,
    title: str = "Keyframe Movement Analysis",
    save_path: Optional[str] = None,
    show: bool = False,
    figsize: Tuple[int, int] = (14, 8)
) -> Figure:
    """
    Plot movement between keyframes only (cleaner view for debugging).
    
    Shows movement direction at each keyframe transition with clear labels.
    
    Args:
        trajectory_data: List of dicts with trajectory info
        robotics_axes: If True, use robotics convention
        title: Plot title
        save_path: If provided, save plot to this path
        show: If True, display the plot
        figsize: Figure size in inches
        
    Returns:
        matplotlib Figure object
    """
    if len(trajectory_data) < 2:
        logger.warning("Not enough trajectory data")
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "Not enough data", ha='center', va='center',
                transform=ax.transAxes, fontsize=14)
        return fig
    
    # Extract data
    frames = np.array([d['frame_index'] for d in trajectory_data])
    x_coords = np.array([d['x'] for d in trajectory_data])
    y_coords = np.array([d['y'] for d in trajectory_data])
    z_coords = np.array([d['z'] for d in trajectory_data])
    is_keyframe = np.array([d.get('is_keyframe', False) for d in trajectory_data])
    
    # Get keyframe indices
    keyframe_mask = is_keyframe
    if not np.any(keyframe_mask):
        # If no keyframes marked, sample at regular intervals
        interval = max(1, len(frames) // 20)
        keyframe_mask = np.zeros(len(frames), dtype=bool)
        keyframe_mask[::interval] = True
        keyframe_mask[-1] = True
    
    kf_indices = np.where(keyframe_mask)[0]
    
    if len(kf_indices) < 2:
        logger.warning("Not enough keyframes")
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "Not enough keyframes", ha='center', va='center',
                transform=ax.transAxes, fontsize=14)
        return fig
    
    # Compute movements between consecutive keyframes
    kf_frames = frames[kf_indices]
    kf_x = x_coords[kf_indices]
    kf_y = y_coords[kf_indices]
    kf_z = z_coords[kf_indices]
    
    # Deltas between keyframes
    dx = np.diff(kf_x)
    dy = np.diff(kf_y)
    dz = np.diff(kf_z)
    kf_mid_frames = (kf_frames[:-1] + kf_frames[1:]) / 2  # Midpoint for bar position
    
    # Define directions based on convention
    if robotics_axes:
        forward_backward = dx
        left_right = -dy
        up_down = dz
        convention = "Robotics"
    else:
        forward_backward = dz
        left_right = dx
        up_down = -dy
        convention = "OpenCV"
    
    # Create figure
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    
    bar_width = (kf_frames[-1] - kf_frames[0]) / (len(kf_frames) * 2)
    
    # Colors
    colors_fb = ['#2ecc71' if v >= 0 else '#e74c3c' for v in forward_backward]
    colors_lr = ['#3498db' if v >= 0 else '#9b59b6' for v in left_right]
    colors_ud = ['#f39c12' if v >= 0 else '#1abc9c' for v in up_down]
    
    # Subplot 1: Forward/Backward
    ax1 = axes[0]
    bars1 = ax1.bar(kf_mid_frames, forward_backward, width=bar_width, color=colors_fb, 
                    edgecolor='black', linewidth=0.5, alpha=0.8)
    ax1.axhline(y=0, color='black', linewidth=1)
    ax1.set_ylabel('Forward/Backward', fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, val in zip(bars1, forward_backward):
        height = bar.get_height()
        label = f'{val:+.2f}'
        y_pos = height + 0.02 * max(abs(forward_backward)) if height >= 0 else height - 0.05 * max(abs(forward_backward))
        ax1.text(bar.get_x() + bar.get_width()/2, y_pos, label, 
                ha='center', va='bottom' if height >= 0 else 'top', fontsize=8, rotation=45)
    
    # Subplot 2: Left/Right
    ax2 = axes[1]
    bars2 = ax2.bar(kf_mid_frames, left_right, width=bar_width, color=colors_lr,
                    edgecolor='black', linewidth=0.5, alpha=0.8)
    ax2.axhline(y=0, color='black', linewidth=1)
    ax2.set_ylabel('Left/Right', fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars2, left_right):
        height = bar.get_height()
        label = f'{val:+.2f}'
        y_pos = height + 0.02 * max(abs(left_right)) if height >= 0 else height - 0.05 * max(abs(left_right))
        ax2.text(bar.get_x() + bar.get_width()/2, y_pos, label,
                ha='center', va='bottom' if height >= 0 else 'top', fontsize=8, rotation=45)
    
    # Subplot 3: Up/Down
    ax3 = axes[2]
    bars3 = ax3.bar(kf_mid_frames, up_down, width=bar_width, color=colors_ud,
                    edgecolor='black', linewidth=0.5, alpha=0.8)
    ax3.axhline(y=0, color='black', linewidth=1)
    ax3.set_ylabel('Up/Down', fontweight='bold')
    ax3.set_xlabel('Frame Number', fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars3, up_down):
        height = bar.get_height()
        label = f'{val:+.2f}'
        y_pos = height + 0.02 * max(abs(up_down)) if height >= 0 else height - 0.05 * max(abs(up_down))
        ax3.text(bar.get_x() + bar.get_width()/2, y_pos, label,
                ha='center', va='bottom' if height >= 0 else 'top', fontsize=8, rotation=45)
    
    # Mark keyframe positions on x-axis
    for kf in kf_frames:
        for ax in axes:
            ax.axvline(x=kf, color='gray', linestyle=':', alpha=0.5, linewidth=0.5)
    
    # Title
    fig.suptitle(f'{title} ({convention} convention)\n'
                 f'{len(kf_indices)} keyframes, {len(frames)} total frames',
                 fontsize=12, fontweight='bold')
    
    # Summary stats
    net_fb = np.sum(forward_backward)
    net_lr = np.sum(left_right)
    net_ud = np.sum(up_down)
    
    summary = (f"Net movement: Forward/Back={net_fb:+.2f}, "
               f"Left/Right={net_lr:+.2f}, Up/Down={net_ud:+.2f}")
    fig.text(0.5, 0.02, summary, ha='center', fontsize=10, 
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved keyframe movement plot to {save_path}")
    
    if show:
        plt.show()
    
    return fig


def compute_path_length(
    trajectory_points: List[Tuple[float, float, float]],
    robotics_axes: bool = False
) -> float:
    """
    Compute total path length in the 2D projection.
    
    Args:
        trajectory_points: List of (x, y, z) camera positions
        robotics_axes: If True, use robotics convention
        
    Returns:
        Total path length in arbitrary units
    """
    if len(trajectory_points) < 2:
        return 0.0
    
    points = np.array(trajectory_points)
    
    if robotics_axes:
        # Use X and Y coordinates (robotics: X-forward, Y-left)
        coords = points[:, :2]  # X, Y
    else:
        # Use X and Z coordinates (OpenCV: X-right, Z-forward)
        coords = points[:, [0, 2]]  # X, Z
    
    # Compute cumulative distance
    diffs = np.diff(coords, axis=0)
    distances = np.linalg.norm(diffs, axis=1)
    
    return float(np.sum(distances))


def plot_trajectory_3d(
    trajectory_points: List[Tuple[float, float, float]],
    robotics_axes: bool = False,
    title: str = "3D Camera Trajectory",
    save_path: Optional[str] = None,
    show: bool = False,
    figsize: Tuple[int, int] = (10, 8)
) -> Figure:
    """
    Create a 3D plot of the camera trajectory.
    
    Args:
        trajectory_points: List of (x, y, z) camera center positions
        robotics_axes: If True, use robotics convention labels
        title: Plot title
        save_path: If provided, save plot to this path
        show: If True, display the plot
        figsize: Figure size in inches
        
    Returns:
        matplotlib Figure object
    """
    if len(trajectory_points) < 1:
        logger.warning("No trajectory points to plot")
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        ax.text2D(0.5, 0.5, "No trajectory data", ha='center', va='center',
                  transform=ax.transAxes, fontsize=14)
        return fig
    
    points = np.array(trajectory_points)
    
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot trajectory
    ax.plot(points[:, 0], points[:, 1], points[:, 2], 'b-', linewidth=1.5)
    
    # Mark start (green) and end (red)
    ax.scatter(*points[0], c='green', s=100, marker='o', label='Start')
    ax.scatter(*points[-1], c='red', s=100, marker='o', label='End')
    
    # Labels based on convention
    if robotics_axes:
        ax.set_xlabel('X (forward)')
        ax.set_ylabel('Y (left)')
        ax.set_zlabel('Z (up)')
        convention = "Robotics"
    else:
        ax.set_xlabel('X (right)')
        ax.set_ylabel('Y (down)')
        ax.set_zlabel('Z (forward)')
        convention = "OpenCV"
    
    ax.set_title(f"{title}\n({convention} Convention)")
    ax.legend()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved 3D trajectory plot to {save_path}")
    
    if show:
        plt.show()
    
    return fig
