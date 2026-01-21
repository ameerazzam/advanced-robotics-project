#!/usr/bin/env python3
"""
Flow-based trajectory tracker CLI.

This uses optical flow to track camera motion and creates discrete "steps"
based on accumulated motion, not fixed frame intervals.

Usage:
    python run_flow.py --video path/to/video.mp4 --plot_out trajectory.png
    
The result shows the FLOW PATTERN of motion:
- Each step = 1 unit of movement
- Direction shows which way camera moved
- Number of frames per step varies based on actual motion speed
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.flow_tracker import FlowTracker, save_flow_trajectory_csv


def plot_flow_trajectory(trajectory_data, title="Flow-Based Camera Trajectory", save_path=None):
    """
    Create professional visualization of flow-based trajectory.
    Shows actual camera path like ArUco tracker output.
    """
    
    if len(trajectory_data) < 2:
        print("Not enough data to plot")
        return
    
    # Extract data
    x = np.array([d['x'] for d in trajectory_data])
    y = np.array([d['y'] for d in trajectory_data])
    z = np.array([d['z'] for d in trajectory_data])
    directions = [d['direction'] for d in trajectory_data]
    frames = [d['frame_index'] for d in trajectory_data]
    num_frames = [d.get('num_frames', 0) for d in trajectory_data]
    
    # Convert to camera movement coordinates
    # X = left/right, Y = up/down (inverted), Z = forward/backward
    cam_right = x          # Positive = moved right
    cam_up = -y            # Positive = moved up (Y points down in image)
    cam_forward = z        # Positive = moved forward
    
    # Create figure (2x2 like ArUco)
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    # =========================================================================
    # 1. 3D Trajectory with Direction Arrows (Top Left)
    # =========================================================================
    ax1 = fig.add_subplot(2, 2, 1, projection='3d')
    
    # Plot the path
    ax1.plot(cam_right, cam_forward, cam_up, 'b-', linewidth=2, label='Camera Path', alpha=0.7)
    
    # Start and end markers
    ax1.scatter(cam_right[0], cam_forward[0], cam_up[0], c='green', s=150, marker='o', 
               label='Start', edgecolors='black', linewidths=2, zorder=5)
    ax1.scatter(cam_right[-1], cam_forward[-1], cam_up[-1], c='red', s=150, marker='X',
               label='End', edgecolors='black', linewidths=2, zorder=5)
    
    # Draw direction arrows along path
    for i in range(len(cam_right) - 1):
        dx = cam_right[i+1] - cam_right[i]
        dy = cam_forward[i+1] - cam_forward[i]
        dz = cam_up[i+1] - cam_up[i]
        
        # Draw arrow
        ax1.quiver(cam_right[i], cam_forward[i], cam_up[i],
                  dx * 0.8, dy * 0.8, dz * 0.8,
                  color='red', arrow_length_ratio=0.3, linewidth=1.5, alpha=0.8)
    
    ax1.set_xlabel('← Left | Right → (steps)', fontweight='bold')
    ax1.set_ylabel('← Back | Forward → (steps)', fontweight='bold')
    ax1.set_zlabel('↓ Down | Up ↑ (steps)', fontweight='bold')
    ax1.set_title('3D Trajectory with Direction', fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Equal aspect ratio
    max_range = max(
        cam_right.max() - cam_right.min(),
        cam_forward.max() - cam_forward.min(),
        cam_up.max() - cam_up.min()
    ) / 2.0 + 0.5
    mid_x = (cam_right.max() + cam_right.min()) / 2
    mid_y = (cam_forward.max() + cam_forward.min()) / 2
    mid_z = (cam_up.max() + cam_up.min()) / 2
    ax1.set_xlim(mid_x - max_range, mid_x + max_range)
    ax1.set_ylim(mid_y - max_range, mid_y + max_range)
    ax1.set_zlim(mid_z - max_range, mid_z + max_range)
    
    # =========================================================================
    # 2. Position vs Step (Top Right) - Like ArUco's Position vs Time
    # =========================================================================
    ax2 = fig.add_subplot(2, 2, 2)
    
    steps = np.arange(len(cam_right))
    ax2.plot(steps, cam_right, 'r-', linewidth=2, label='Right/Left', marker='o', markersize=4)
    ax2.plot(steps, cam_up, 'g-', linewidth=2, label='Up/Down', marker='s', markersize=4)
    ax2.plot(steps, cam_forward, 'b-', linewidth=2, label='Forward/Back', marker='^', markersize=4)
    
    ax2.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax2.set_xlabel('Step Number', fontweight='bold')
    ax2.set_ylabel('Position (steps from start)', fontweight='bold')
    ax2.set_title('Position vs Step', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # =========================================================================
    # 3. Top-Down View (Bottom Left) - Bird's eye view
    # =========================================================================
    ax3 = fig.add_subplot(2, 2, 3)
    
    # Plot path
    ax3.plot(cam_right, cam_forward, 'b-', linewidth=2, alpha=0.7)
    
    # Draw arrows for each segment
    for i in range(len(cam_right) - 1):
        dx = cam_right[i+1] - cam_right[i]
        dy = cam_forward[i+1] - cam_forward[i]
        if abs(dx) > 0.01 or abs(dy) > 0.01:
            ax3.annotate('', xy=(cam_right[i+1], cam_forward[i+1]),
                        xytext=(cam_right[i], cam_forward[i]),
                        arrowprops=dict(arrowstyle='->', color='blue', lw=1.5))
    
    # Markers
    ax3.scatter(cam_right[0], cam_forward[0], c='green', s=200, marker='o',
               label='Start', edgecolors='black', linewidths=2, zorder=5)
    ax3.scatter(cam_right[-1], cam_forward[-1], c='red', s=200, marker='X',
               label='End', edgecolors='black', linewidths=2, zorder=5)
    
    # Step numbers
    for i in range(1, len(cam_right)):
        ax3.annotate(f'{i}', (cam_right[i], cam_forward[i]), fontsize=8, 
                    ha='left', va='bottom', color='darkblue')
    
    ax3.set_xlabel('← Left | Right → (steps)', fontweight='bold')
    ax3.set_ylabel('← Back | Forward → (steps)', fontweight='bold')
    ax3.set_title('Top-Down View (Bird\'s Eye)', fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.axis('equal')
    ax3.axhline(y=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    ax3.axvline(x=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    
    # =========================================================================
    # 4. Front View (Bottom Right) - Left/Right vs Up/Down
    # =========================================================================
    ax4 = fig.add_subplot(2, 2, 4)
    
    # Plot path
    ax4.plot(cam_right, cam_up, 'b-', linewidth=2, alpha=0.7)
    
    # Draw arrows
    for i in range(len(cam_right) - 1):
        dx = cam_right[i+1] - cam_right[i]
        dy = cam_up[i+1] - cam_up[i]
        if abs(dx) > 0.01 or abs(dy) > 0.01:
            ax4.annotate('', xy=(cam_right[i+1], cam_up[i+1]),
                        xytext=(cam_right[i], cam_up[i]),
                        arrowprops=dict(arrowstyle='->', color='blue', lw=1.5))
    
    # Markers
    ax4.scatter(cam_right[0], cam_up[0], c='green', s=200, marker='o',
               label='Start', edgecolors='black', linewidths=2, zorder=5)
    ax4.scatter(cam_right[-1], cam_up[-1], c='red', s=200, marker='X',
               label='End', edgecolors='black', linewidths=2, zorder=5)
    
    # Step numbers
    for i in range(1, len(cam_right)):
        ax4.annotate(f'{i}', (cam_right[i], cam_up[i]), fontsize=8,
                    ha='left', va='bottom', color='darkblue')
    
    ax4.set_xlabel('← Left | Right → (steps)', fontweight='bold')
    ax4.set_ylabel('↓ Down | Up ↑ (steps)', fontweight='bold')
    ax4.set_title('Front View (Left/Right vs Up/Down)', fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.axis('equal')
    ax4.axhline(y=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    ax4.axvline(x=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    
    # =========================================================================
    # Add Statistics Text Box
    # =========================================================================
    # Calculate distance from start to end
    end_distance = np.sqrt(cam_right[-1]**2 + cam_up[-1]**2 + cam_forward[-1]**2)
    total_path = sum(np.sqrt(np.diff(cam_right)**2 + np.diff(cam_up)**2 + np.diff(cam_forward)**2))
    
    # Count directions
    dir_counts = {}
    for d in directions:
        if d != 'start':
            dir_counts[d] = dir_counts.get(d, 0) + 1
    
    stats_text = (
        f"STATISTICS\n"
        f"{'─'*25}\n"
        f"Total steps: {len(cam_right)-1}\n"
        f"Total path length: {total_path:.1f} steps\n"
        f"Distance from start: {end_distance:.2f} steps\n"
        f"{'─'*25}\n"
        f"Movement breakdown:\n"
    )
    for d, c in sorted(dir_counts.items(), key=lambda x: -x[1]):
        stats_text += f"  {d}: {c} steps\n"
    
    stats_text += (
        f"{'─'*25}\n"
        f"Final position:\n"
        f"  Right/Left: {cam_right[-1]:+.1f}\n"
        f"  Up/Down: {cam_up[-1]:+.1f}\n"
        f"  Fwd/Back: {cam_forward[-1]:+.1f}"
    )
    
    fig.text(0.02, 0.02, stats_text, fontsize=9, fontfamily='monospace',
             verticalalignment='bottom',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))
    
    plt.tight_layout(rect=[0.12, 0.02, 1, 0.96])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Flow-based camera trajectory tracker",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This tracker creates discrete "steps" based on accumulated optical flow motion.
Each step represents 1 unit of movement in a direction (left/right/up/down).

The result shows the FLOW PATTERN - if you moved in a loop, it should show a loop!

Example:
    python run_flow.py --video video.mp4 --threshold 30 --plot_out trajectory.png
        """
    )
    
    parser.add_argument('--video', type=str, required=True, help='Path to video file')
    parser.add_argument('--threshold', type=float, default=15.0,
                       help='Pixel motion threshold to trigger a step. '
                            'Lower = more sensitive. Try: 10 (very fast), 15 (fast), 30 (normal), 50 (slow)')
    parser.add_argument('--csv_out', type=str, default=None, help='Path to save CSV')
    parser.add_argument('--plot_out', type=str, default=None, help='Path to save plot')
    parser.add_argument('--visualize', action='store_true', help='Show tracking video')
    parser.add_argument('--max_frames', type=int, default=None, help='Max frames to process')
    
    args = parser.parse_args()
    
    # Validate video path
    if not Path(args.video).exists():
        print(f"Error: Video not found: {args.video}", file=sys.stderr)
        return 1
    
    # Create tracker
    tracker = FlowTracker(motion_threshold=args.threshold)
    
    # Process video
    print(f"\nProcessing video: {args.video}")
    print(f"Motion threshold: {args.threshold} pixels per step")
    print("-" * 50)
    
    steps = tracker.process_video(
        args.video,
        max_frames=args.max_frames,
        visualize=args.visualize
    )
    
    # Get trajectory data
    trajectory_data = tracker.get_trajectory_data()
    stats = tracker.get_statistics()
    
    # Print summary
    print("\n" + "=" * 50)
    print("FLOW TRAJECTORY SUMMARY")
    print("=" * 50)
    print(f"Total steps: {stats['num_steps']}")
    print(f"Total frames: {stats['total_frames']}")
    print(f"Avg frames per step: {stats.get('avg_frames_per_step', 0):.1f}")
    print("\nDirection counts:")
    for direction, count in stats.get('direction_counts', {}).items():
        if count > 0:
            print(f"  {direction}: {count} steps")
    print("=" * 50)
    
    # Print step sequence
    print("\nStep sequence:")
    for step in steps:
        print(f"  Step {step.step_index}: {step.direction_name:>6} "
              f"(frames {step.start_frame:>4}-{step.end_frame:>4}, "
              f"{step.num_frames:>3} frames)")
    
    # Save CSV
    if args.csv_out:
        save_flow_trajectory_csv(trajectory_data, args.csv_out)
    
    # Save/show plot
    if args.plot_out or not args.csv_out:
        plot_flow_trajectory(
            trajectory_data,
            title=f"Flow-Based Trajectory ({stats['num_steps']} steps)",
            save_path=args.plot_out
        )
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
