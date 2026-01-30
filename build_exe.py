"""
Build standalone EXE files for 6DoF Motion Estimation Tool.

This script creates two executables:
  1. motion_6dof.exe - Unified tool (interactive menu + CLI for both flows)
  2. sift_tracker.exe - Standalone video tracker (Flow B only)

Requirements:
  pip install pyinstaller

Usage:
  python build_exe.py
  
Output will be in the 'dist' folder.
"""

import subprocess
import sys
import os
from pathlib import Path


def check_pyinstaller():
    """Check if PyInstaller is installed."""
    try:
        import PyInstaller
        print(f"[OK] PyInstaller version: {PyInstaller.__version__}")
        return True
    except ImportError:
        print("[ERROR] PyInstaller not installed!")
        print("  Install with: pip install pyinstaller")
        return False


def build_main_exe():
    """Build the main unified executable."""
    print("\n" + "=" * 60)
    print("Building motion_6dof.exe (main unified tool)")
    print("=" * 60)
    
    # Get absolute paths
    project_dir = Path(__file__).parent.absolute()
    src_path = project_dir / "src"
    finalsift_path = project_dir / "finalSift.py"
    main_path = project_dir / "main.py"
    
    cmd = [
        sys.executable, '-m', 'PyInstaller',
        '--name=motion_6dof',
        '--onefile',
        '--console',  # Keep console for output
        f'--distpath={project_dir / "dist"}',
        f'--workpath={project_dir / "build"}',
        f'--specpath={project_dir / "build"}',
        '--clean',
        # Include the src folder (use absolute path)
        f'--add-data={src_path};src',
        # Include finalSift for video mode
        f'--add-data={finalsift_path};.',
        # Hidden imports for all dependencies
        '--hidden-import=scipy.spatial.transform',
        '--hidden-import=scipy.ndimage',
        '--hidden-import=cv2',
        '--hidden-import=numpy',
        '--hidden-import=matplotlib',
        '--hidden-import=matplotlib.pyplot',
        '--hidden-import=matplotlib.backends.backend_agg',
        '--hidden-import=mpl_toolkits.mplot3d',
        '--hidden-import=PIL',
        '--hidden-import=scipy',
        '--hidden-import=scipy.optimize',
        '--collect-submodules=scipy',
        str(main_path)
    ]
    
    print(f"Running: {' '.join(cmd[:5])}...")
    result = subprocess.run(cmd, capture_output=False)
    
    if result.returncode == 0:
        print("[OK] motion_6dof.exe built successfully!")
        return True
    else:
        print("[ERROR] Failed to build motion_6dof.exe")
        return False


def build_sift_tracker_exe():
    """Build the standalone video tracker executable."""
    print("\n" + "=" * 60)
    print("Building sift_tracker.exe (video tracker only)")
    print("=" * 60)
    
    # Get absolute paths
    project_dir = Path(__file__).parent.absolute()
    finalsift_path = project_dir / "finalSift.py"
    
    cmd = [
        sys.executable, '-m', 'PyInstaller',
        '--name=sift_tracker',
        '--onefile',
        '--console',  # Keep console for output
        f'--distpath={project_dir / "dist"}',
        f'--workpath={project_dir / "build"}',
        f'--specpath={project_dir / "build"}',
        '--clean',
        # Hidden imports
        '--hidden-import=scipy.spatial.transform',
        '--hidden-import=scipy.ndimage',
        '--hidden-import=cv2',
        '--hidden-import=numpy',
        '--hidden-import=matplotlib',
        '--hidden-import=matplotlib.pyplot',
        '--hidden-import=matplotlib.backends.backend_agg',
        '--hidden-import=mpl_toolkits.mplot3d',
        '--collect-submodules=scipy',
        str(finalsift_path)
    ]
    
    print(f"Running: {' '.join(cmd[:5])}...")
    result = subprocess.run(cmd, capture_output=False)
    
    if result.returncode == 0:
        print("[OK] sift_tracker.exe built successfully!")
        return True
    else:
        print("[ERROR] Failed to build sift_tracker.exe")
        return False


def main():
    print("=" * 60)
    print("6DoF Motion Estimation - EXE Builder")
    print("=" * 60)
    
    # Check PyInstaller
    if not check_pyinstaller():
        return 1
    
    # Create dist folder
    os.makedirs("dist", exist_ok=True)
    
    # Build both executables
    success1 = build_main_exe()
    success2 = build_sift_tracker_exe()
    
    print("\n" + "=" * 60)
    print("BUILD SUMMARY")
    print("=" * 60)
    
    dist_path = Path("dist").absolute()
    
    if success1:
        exe1 = dist_path / "motion_6dof.exe"
        print(f"[OK] motion_6dof.exe: {exe1}")
    else:
        print("[FAILED] motion_6dof.exe")
    
    if success2:
        exe2 = dist_path / "sift_tracker.exe"
        print(f"[OK] sift_tracker.exe: {exe2}")
    else:
        print("[FAILED] sift_tracker.exe")
    
    print("\nUsage examples:")
    print("  motion_6dof.exe                    # Interactive menu")
    print("  motion_6dof.exe --img1 a.jpg --img2 b.jpg --out_dir results")
    print("  motion_6dof.exe --video vid.mp4 --out_dir results")
    print("  sift_tracker.exe --video vid.mp4 --out_dir results")
    print("=" * 60)
    
    return 0 if (success1 and success2) else 1


if __name__ == "__main__":
    sys.exit(main())
