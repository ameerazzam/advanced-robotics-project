# Video Trajectory Estimation Guide

## How It Works: The Pipeline

This system estimates **how your camera moved** (translation trajectory) from a monocular video. Here's the step-by-step process:

### 1. **Feature Detection** (Frame-by-Frame)
- Uses **Shi-Tomasi corner detector** (`goodFeaturesToTrack`) to find "trackable" points
- Looks for corners/edges that are easy to track across frames
- Detects up to 1000 features per frame (configurable)

### 2. **Feature Tracking** (Optical Flow)
- Uses **Lucas-Kanade optical flow** (`calcOpticalFlowPyrLK`) to track features between frames
- **Forward-backward verification**: Tracks forward, then backward, checks consistency
- Filters out bad tracks (motion blur, occlusions, etc.)
- This is MORE ROBUST than descriptor matching for consecutive frames

### 3. **Pose Estimation** (Essential Matrix)
- Takes tracked feature correspondences
- Computes **Essential Matrix** using RANSAC (robust to outliers)
- Recovers **rotation** and **translation direction** (unit vector)
- Filters out bad estimates (too few inliers)

### 4. **Translation Focus** (De-emphasize Rotation)
- **Key innovation**: Small rotations (< 6°) are blended with identity
- `rotation_weight` parameter controls how much rotation affects the trajectory
- Lower `rotation_weight` = less affected by hand shake
- This makes the trajectory focus on **translation** (actual movement) not rotation

### 5. **Scale Estimation** (How Far Did You Move?)
Since monocular vision can't tell absolute distance, we estimate scale:
- **`flow_magnitude`** (default): Uses median optical flow magnitude
  - More flow = camera moved more = larger step
  - Typical: 5-20 pixels flow → 0.5-2.0 units step
- **`fixed`**: Fixed step size (every frame moves same distance)
- **`adaptive`**: Combines flow magnitude + inlier count

### 6. **Keyframe Strategy** (Reduce Drift)
- Tracks each frame against a **keyframe** (not previous frame)
- Keyframe switches when:
  - Too much motion accumulated (> `keyframe_threshold` pixels)
  - Too few features tracked (< `min_inliers`)
  - Minimum frames passed (`keyframe_min_frames`)
- This reduces drift and makes trajectory more stable

### 7. **Temporal Smoothing** (Clean Output)
- Applies **moving average filter** to smooth noisy trajectory
- Window size: `smoothing_window` (default: 7 frames)
- Removes outliers (sudden jumps > 2.5 standard deviations)
- Final output: Smooth, interpretable path

### 8. **World Frame Accumulation**
- Transforms each translation to a consistent world frame
- Accumulates positions: `P_new = P_old + translation_scaled`
- Output: List of (x, y, z) positions showing camera path

---

## What Video Should You Use?

### ✅ **GOOD Videos** (Work Well):
1. **Handheld camera moving in room**
   - Move camera: right → left → up → down
   - Keep scene in view (don't rotate too much)
   - Good lighting, textured surfaces (walls, furniture, etc.)

2. **Camera on tripod/rig moving**
   - Pan/tilt/dolly movements
   - Smooth, controlled motion
   - Clear scene with features

3. **Indoor/outdoor scenes with texture**
   - Walls, floors, objects with corners/edges
   - Avoid: blank walls, sky, uniform surfaces

### ❌ **BAD Videos** (Won't Work Well):
1. **Pure rotation** (camera spinning in place)
   - No translation = no trajectory
   - System is designed to ignore pure rotation

2. **Too fast motion** (motion blur)
   - Features get blurred, tracking fails
   - Solution: Use higher FPS video or slow down

3. **Low texture** (blank wall, sky)
   - Not enough features to track
   - Solution: Add objects/texture to scene

4. **Too dark/bright** (poor lighting)
   - Features hard to detect
   - Solution: Improve lighting

### 📹 **Recommended Test Video**:
- **Duration**: 10-30 seconds
- **Resolution**: 720p or higher (1920x1080 ideal)
- **FPS**: 30 FPS (standard)
- **Content**: 
  - Start: Camera pointing at textured wall/room
  - Move: Slowly pan right (2-3 seconds)
  - Move: Slowly pan left (2-3 seconds)  
  - Move: Slowly tilt up (2-3 seconds)
  - Move: Slowly tilt down (2-3 seconds)
  - End: Return to start position (optional, creates loop)

---

## Parameters You Can Adjust

### **Essential Parameters** (Most Important):

#### 1. `--min_inliers` (default: 20)
- **What**: Minimum feature matches needed for valid pose
- **Lower** (10-15): More sensitive, but noisier
- **Higher** (30-50): More stable, but may miss small movements
- **When to adjust**: 
  - Too many failures → lower it
  - Too noisy → raise it

#### 2. `--smoothing` (default: 7)
- **What**: Window size for temporal smoothing (must be odd: 3, 5, 7, 9, 11...)
- **Lower** (3-5): Less smoothing, more detail but noisier
- **Higher** (9-15): More smoothing, cleaner but may lose fine movements
- **When to adjust**:
  - Trajectory too jagged → increase
  - Trajectory too smooth (loses detail) → decrease

#### 3. `--rotation_weight` (default: 0.3)
- **What**: How much rotation affects trajectory (0-1)
- **Lower** (0.1-0.2): Ignore rotation more, pure translation focus
- **Higher** (0.5-0.8): Include more rotation in trajectory
- **When to adjust**:
  - Hand shake causing noise → lower it
  - Want to see rotation effects → raise it

#### 3b. `--dominant_direction` (default: 0.6) ⭐ **NEW - Great for reducing shake!**
- **What**: If one movement direction dominates (> this % of total), filter out other axes
- **How it works**: 
  - If you're moving left (60%+ of movement), it filters out small up/down shake
  - Prevents vertical shake from polluting horizontal movement
- **Lower** (0.4-0.5): Less aggressive, keeps more detail
- **Higher** (0.7-0.8): More aggressive, cleaner single-axis movement
- **Set to 0**: Disable filtering (keep all axes)
- **When to adjust**:
  - **Moving left but seeing up/down noise** → increase to 0.7-0.8
  - **Want to see all movement** → decrease to 0.4-0.5 or set to 0
  - **Hand shake in one axis polluting others** → increase it

#### 4. `--keyframe_threshold` (default: 30.0 pixels)
- **What**: Motion threshold to switch keyframe
- **Lower** (15-20): Switch keyframes more often (more stable, slower)
- **Higher** (50-100): Switch keyframes less often (faster, may drift more)
- **When to adjust**:
  - Trajectory drifting → lower it
  - Processing too slow → raise it

### **Scale Estimation Parameters**:

#### 5. `--scale_method` (default: 'flow_magnitude')
- **Options**:
  - `flow_magnitude`: Use optical flow to estimate step size (recommended)
  - `fixed`: Fixed step size (all steps same size)
  - `adaptive`: Combines flow + inlier count
- **When to use**:
  - `flow_magnitude`: General use (default)
  - `fixed`: When you want uniform steps regardless of motion
  - `adaptive`: When you want to balance flow and tracking quality

#### 6. `--fixed_step` (default: 1.0)
- **What**: Step size when `scale_method=fixed`
- **Lower** (0.5): Smaller steps, more detailed trajectory
- **Higher** (2.0): Larger steps, coarser trajectory
- **Only used when**: `--scale_method fixed`

### **Advanced Parameters**:

#### 7. `--keyframe_min_frames` (default: 10)
- **What**: Minimum frames between keyframe switches
- **Lower** (5): Allow more frequent switches
- **Higher** (20): Force longer keyframe periods
- **Usually**: Leave as default

#### 8. `--calibration` (optional)
- **What**: Path to camera calibration file (`camera_k.txt`)
- **Format**: 3x3 matrix (fx, fy, cx, cy)
- **When to use**: If you have camera calibration, use it for better accuracy
- **If not provided**: Uses generic calibration based on image size

#### 9. `--max_frames` (optional)
- **What**: Limit number of frames to process
- **Useful**: For testing on long videos
- **Example**: `--max_frames 100` (process first 100 frames)

#### 10. `--visualize` (flag)
- **What**: Show real-time tracking visualization
- **Shows**: Feature tracks, frame number, keyframe info
- **Useful**: Debugging, understanding what's happening

---

## Example Commands

### **Basic Usage** (Recommended Starting Point):
```bash
python run_video_trajectory.py \
    --video my_video.mp4 \
    --plot_out trajectory.png \
    --calibration camera_k.txt
```

### **Noisy Trajectory?** (Increase Smoothing):
```bash
python run_video_trajectory.py \
    --video my_video.mp4 \
    --plot_out trajectory.png \
    --smoothing 11 \
    --rotation_weight 0.2
```

### **Hand Shake in Wrong Axis?** (Use Dominant Direction Filter):
```bash
# Example: Moving left but seeing up/down shake
python run_video_trajectory.py \
    --video my_video.mp4 \
    --plot_out trajectory.png \
    --dominant_direction 0.7 \
    --rotation_weight 0.2
```

### **Too Many Failures?** (Lower Thresholds):
```bash
python run_video_trajectory.py \
    --video my_video.mp4 \
    --plot_out trajectory.png \
    --min_inliers 15 \
    --keyframe_threshold 20.0
```

### **Want Fixed Step Size** (Uniform Steps):
```bash
python run_video_trajectory.py \
    --video my_video.mp4 \
    --plot_out trajectory.png \
    --scale_method fixed \
    --fixed_step 1.0
```

### **Debug Mode** (See What's Happening):
```bash
python run_video_trajectory.py \
    --video my_video.mp4 \
    --plot_out trajectory.png \
    --visualize \
    --max_frames 100
```

---

## Understanding the Output

### **Plot Visualization** (4 panels):

1. **3D Trajectory** (Top Left)
   - Shows full 3D path
   - Green dot = Start
   - Red X = End
   - Arrows = Direction

2. **Position vs Frame** (Top Right)
   - X, Y, Z coordinates over time
   - Shows how each axis changes
   - Noisy = need more smoothing

3. **Top-Down View** (Bottom Left)
   - 2D view from above
   - X-axis = Left/Right
   - Y-axis = Forward/Back
   - **This is the main view** - shows your movement pattern

4. **Front View** (Bottom Right)
   - 2D view from front
   - X-axis = Left/Right
   - Y-axis = Up/Down

### **What to Look For**:

✅ **Good Trajectory**:
- Smooth curves (not jagged)
- Clear movement patterns (right → left → up visible)
- Consistent scale (steps similar size)
- No sudden jumps

❌ **Bad Trajectory** (Adjust Parameters):
- **Jagged/Noisy**: Increase `--smoothing`
- **Too many failures**: Lower `--min_inliers`
- **Drifting**: Lower `--keyframe_threshold`
- **Can't see movement**: Check video has actual translation (not just rotation)

---

## Troubleshooting

### Problem: "Too many failed frames"
**Solution**: 
- Lower `--min_inliers` (try 15)
- Lower `--keyframe_threshold` (try 20)
- Check video has enough texture

### Problem: "Trajectory too noisy/jagged"
**Solution**:
- Increase `--smoothing` (try 9 or 11)
- Lower `--rotation_weight` (try 0.2)
- Use `--dominant_direction 0.7` to filter shake in non-dominant axes
- Check video isn't too shaky

### Problem: "Moving left but seeing up/down movement" (hand shake)
**Solution**:
- **Use dominant direction filter**: `--dominant_direction 0.7` or `0.8`
- This will filter out small vertical shake when horizontal movement dominates
- Also try: `--rotation_weight 0.2` to reduce rotation effects

### Problem: "Trajectory doesn't match my movement"
**Solution**:
- Make sure video has **translation** (not just rotation)
- Try `--scale_method adaptive`
- Check camera calibration is correct

### Problem: "Processing too slow"
**Solution**:
- Use `--max_frames` to limit frames
- Increase `--keyframe_threshold` (fewer switches)
- Process lower resolution video

---

## Quick Test Workflow

1. **Start Simple**:
   ```bash
   python run_video_trajectory.py --video test.mp4 --plot_out test.png
   ```

2. **Check Results**:
   - Open `test.png`
   - Is trajectory smooth?
   - Does it match your movement?

3. **Adjust if Needed**:
   - Noisy? → Add `--smoothing 11`
   - Failures? → Add `--min_inliers 15`
   - Too much rotation? → Add `--rotation_weight 0.2`

4. **Iterate**:
   - Try different parameters
   - Compare results
   - Find what works for your video

---

## Key Concepts Summary

- **Optical Flow**: Tracks features between frames (more robust than matching)
- **Essential Matrix**: Estimates camera motion (rotation + translation)
- **Keyframes**: Stable reference frames (reduces drift)
- **Rotation De-emphasis**: Ignores small rotations (hand shake)
- **Temporal Smoothing**: Averages over time (removes noise)
- **Scale Ambiguity**: Monocular vision can't tell absolute distance (estimated from flow)

The system is designed to answer: **"How did the camera move?"** in terms of translation, while ignoring small rotations that don't represent actual movement.
