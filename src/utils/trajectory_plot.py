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
    title: str = "Camera Trajectory Analysis",
    save_path: Optional[str] = None,
    show: bool = False,
    figsize: Tuple[int, int] = (20, 14)
) -> Figure:
    """
    Create a comprehensive plot with multiple 2D views, 3D trajectory, and X,Y,Z time series.
    
    Layout (3 rows x 4 cols):
    - Row 1: 2D (L/R vs Up/Down), 2D (L/R vs Fwd/Back), 3D main view, 3D top view
    - Row 2: 2D (Fwd/Back vs Up/Down), empty/stats, 3D front view, 3D side view
    - Row 3: X time series, Y time series, Z time series, (combined or stats)
    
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
    
    # Filter successful points
    successful_mask = success == 1
    num_success = np.sum(successful_mask)
    num_failed = len(success) - num_success
    
    x_success = x_coords[successful_mask]
    y_success = y_coords[successful_mask]
    z_success = z_coords[successful_mask]
    
    # Create figure with 3x4 grid
    fig = plt.figure(figsize=figsize)
    
    # Row 1: 2D views and 3D main
    ax_2d_lr_ud = fig.add_subplot(3, 4, 1)      # Left/Right vs Up/Down
    ax_2d_lr_fb = fig.add_subplot(3, 4, 2)      # Left/Right vs Forward/Back
    ax_3d_main = fig.add_subplot(3, 4, 3, projection='3d')  # 3D main
    ax_3d_top = fig.add_subplot(3, 4, 4, projection='3d')   # 3D top view
    
    # Row 2: More 2D views and 3D angles
    ax_2d_fb_ud = fig.add_subplot(3, 4, 5)      # Forward/Back vs Up/Down
    ax_stats = fig.add_subplot(3, 4, 6)          # Stats panel
    ax_3d_front = fig.add_subplot(3, 4, 7, projection='3d')  # 3D front view
    ax_3d_side = fig.add_subplot(3, 4, 8, projection='3d')   # 3D side view
    
    # Row 3: Time series
    ax_x = fig.add_subplot(3, 4, 9)
    ax_y = fig.add_subplot(3, 4, 10, sharex=ax_x)
    ax_z = fig.add_subplot(3, 4, 11, sharex=ax_x)
    ax_combined = fig.add_subplot(3, 4, 12, sharex=ax_x)  # Combined time series
    
    # Define conventions and axis meanings
    if robotics_axes:
        convention = "Robotics"
        x_meaning = "X (Forward)"
        y_meaning = "Y (Left)"
        z_meaning = "Z (Up)"
        # For 2D plots, we transform to intuitive directions
        right_left = -y_success      # -Y = Right in robotics
        up_down = z_success          # Z = Up in robotics
        fwd_back = x_success         # X = Forward in robotics
    else:
        convention = "OpenCV"
        x_meaning = "X (Right)"
        y_meaning = "Y (Down)"
        z_meaning = "Z (Forward)"
        # For 2D plots
        right_left = x_success       # X = Right in OpenCV
        up_down = -y_success         # -Y = Up in OpenCV (Y points down)
        fwd_back = z_success         # Z = Forward in OpenCV
    
    # Helper function for 2D plots
    def plot_2d(ax, h_data, v_data, h_label, v_label, plot_title):
        if len(h_data) > 0:
            ax.plot(h_data, v_data, 'b-', linewidth=1.5, zorder=2)
            ax.scatter(h_data[0], v_data[0], c='green', s=150, marker='o', 
                      label='Start', zorder=3, edgecolors='darkgreen', linewidths=2)
            ax.scatter(h_data[-1], v_data[-1], c='red', s=150, marker='o',
                      label='End', zorder=3, edgecolors='darkred', linewidths=2)
            if len(h_data) > 2:
                ax.scatter(h_data[1:-1], v_data[1:-1], c='blue', s=10, alpha=0.4, zorder=1)
        ax.set_xlabel(h_label, fontsize=10, fontweight='bold')
        ax.set_ylabel(v_label, fontsize=10, fontweight='bold')
        ax.set_title(plot_title, fontsize=10)
        ax.set_aspect('equal', adjustable='datalim')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.5)
        ax.axvline(x=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.5)
        ax.legend(loc='upper left', fontsize=7)
    
    # === 2D Plot 1: Left/Right vs Up/Down ===
    plot_2d(ax_2d_lr_ud, right_left, up_down, 
            "← Left | Right →", "↑ Up | Down ↓", 
            "Left/Right vs Up/Down")
    
    # === 2D Plot 2: Left/Right vs Forward/Back ===
    plot_2d(ax_2d_lr_fb, right_left, fwd_back,
            "← Left | Right →", "↑ Forward | Back ↓",
            "Left/Right vs Forward/Back (Top View)")
    
    # === 2D Plot 3: Forward/Back vs Up/Down ===
    plot_2d(ax_2d_fb_ud, fwd_back, up_down,
            "← Back | Forward →", "↑ Up | Down ↓",
            "Forward/Back vs Up/Down (Side View)")
    
    # === Stats Panel ===
    ax_stats.axis('off')
    if len(x_success) > 0:
        stats_text = (
            f"TRAJECTORY STATISTICS\n"
            f"{'='*30}\n\n"
            f"Successful poses: {num_success}/{len(success)}\n"
            f"Failed poses: {num_failed}\n"
            f"Success rate: {100*num_success/len(success):.1f}%\n\n"
            f"Final Position:\n"
            f"  X: {x_success[-1]:+.2f}\n"
            f"  Y: {y_success[-1]:+.2f}\n"
            f"  Z: {z_success[-1]:+.2f}\n\n"
            f"Movement Range:\n"
            f"  L/R: {right_left.min():.1f} to {right_left.max():.1f}\n"
            f"  U/D: {up_down.min():.1f} to {up_down.max():.1f}\n"
            f"  F/B: {fwd_back.min():.1f} to {fwd_back.max():.1f}\n\n"
            f"Convention: {convention}"
        )
        ax_stats.text(0.1, 0.9, stats_text, transform=ax_stats.transAxes,
                     fontsize=10, verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    # === 3D Plots ===
    def plot_3d(ax, elev, azim, plot_title):
        if len(x_success) > 0:
            ax.plot(x_success, y_success, z_success, 'b-', linewidth=1.5)
            ax.scatter(x_success[0], y_success[0], z_success[0], c='green', s=100, 
                      marker='o', edgecolors='darkgreen', linewidths=1.5)
            ax.scatter(x_success[-1], y_success[-1], z_success[-1], c='red', s=100,
                      marker='o', edgecolors='darkred', linewidths=1.5)
            ax.scatter(x_success[1:-1], y_success[1:-1], z_success[1:-1], 
                      c='blue', s=8, alpha=0.4)
        ax.set_xlabel(x_meaning, fontsize=8)
        ax.set_ylabel(y_meaning, fontsize=8)
        ax.set_zlabel(z_meaning, fontsize=8)
        ax.set_title(plot_title, fontsize=10)
        ax.view_init(elev=elev, azim=azim)
        
        # Set equal aspect
        if len(x_success) > 0:
            max_range = max(
                x_success.max() - x_success.min(),
                y_success.max() - y_success.min(),
                z_success.max() - z_success.min()
            ) / 2.0
            if max_range > 0:
                mid_x = (x_success.max() + x_success.min()) / 2
                mid_y = (y_success.max() + y_success.min()) / 2
                mid_z = (z_success.max() + z_success.min()) / 2
                ax.set_xlim(mid_x - max_range, mid_x + max_range)
                ax.set_ylim(mid_y - max_range, mid_y + max_range)
                ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plot_3d(ax_3d_main, elev=20, azim=45, plot_title="3D View (Perspective)")
    plot_3d(ax_3d_top, elev=90, azim=0, plot_title="3D View (From Above)")
    plot_3d(ax_3d_front, elev=0, azim=0, plot_title="3D View (From Front)")
    plot_3d(ax_3d_side, elev=0, azim=90, plot_title="3D View (From Side)")
    
    # === Time Series Plots ===
    colors = ['#e74c3c', '#27ae60', '#3498db']
    coords_all = [x_coords, y_coords, z_coords]
    axes_ts = [ax_x, ax_y, ax_z]
    meanings = [x_meaning, y_meaning, z_meaning]
    
    for ax, coord, meaning, color in zip(axes_ts, coords_all, meanings, colors):
        ax.plot(frames, coord, '-', color=color, linewidth=1.2, alpha=0.8)
        ax.scatter(frames[successful_mask], coord[successful_mask], 
                   c=color, s=12, alpha=0.7, zorder=3)
        failed_mask = ~successful_mask
        if np.any(failed_mask):
            ax.scatter(frames[failed_mask], coord[failed_mask], 
                      c='gray', s=4, alpha=0.3, zorder=1)
        ax.set_ylabel(meaning, fontsize=9, fontweight='bold')
        ax.set_xlabel('Frame', fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.5)
    
    # === Combined Time Series ===
    ax_combined.plot(frames, x_coords, '-', color='#e74c3c', linewidth=1, alpha=0.8, label=x_meaning)
    ax_combined.plot(frames, y_coords, '-', color='#27ae60', linewidth=1, alpha=0.8, label=y_meaning)
    ax_combined.plot(frames, z_coords, '-', color='#3498db', linewidth=1, alpha=0.8, label=z_meaning)
    ax_combined.set_ylabel('Position', fontsize=9, fontweight='bold')
    ax_combined.set_xlabel('Frame', fontsize=9)
    ax_combined.set_title('All Coordinates', fontsize=10)
    ax_combined.grid(True, alpha=0.3, linestyle='--')
    ax_combined.axhline(y=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.5)
    ax_combined.legend(loc='upper right', fontsize=8)
    
    # Main title
    fig.suptitle(f"{title} ({convention} Convention)", fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved full trajectory plot to {save_path}")
    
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
