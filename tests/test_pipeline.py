"""
Unit tests for the main pipeline.
"""

import pytest
import numpy as np
import cv2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import MotionEstimationPipeline


@pytest.fixture
def sample_image_pair():
    """Create a pair of test images with known transformation."""
    # Create checkerboard pattern
    size = 480
    square_size = 60
    img1 = np.zeros((size, size), dtype=np.uint8)
    for i in range(0, size, square_size):
        for j in range(0, size, square_size):
            if ((i // square_size) + (j // square_size)) % 2 == 0:
                img1[i:i+square_size, j:j+square_size] = 255
    
    # Create transformed version
    angle = 5
    tx, ty = 30, 20
    center = (size // 2, size // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    M[0, 2] += tx
    M[1, 2] += ty
    img2 = cv2.warpAffine(img1, M, (size, size))
    
    return img1, img2


class TestMotionEstimationPipeline:
    """Test cases for MotionEstimationPipeline."""
    
    def test_initialization(self):
        """Test pipeline initialization."""
        pipeline = MotionEstimationPipeline()
        
        assert pipeline.feature_extractor is not None
        assert pipeline.feature_matcher is not None
        assert pipeline.motion_estimator is not None
        assert pipeline.camera_calibration is not None
    
    def test_initialization_with_params(self):
        """Test initialization with custom parameters."""
        pipeline = MotionEstimationPipeline(
            feature_extractor="orb",
            matcher_type="brute_force",
            max_features=1000
        )
        
        assert pipeline.feature_extractor_type == "orb"
        assert pipeline.matcher_type == "brute_force"
    
    def test_estimate_motion(self, sample_image_pair):
        """Test complete motion estimation pipeline."""
        img1, img2 = sample_image_pair
        
        pipeline = MotionEstimationPipeline(
            feature_extractor="sift",
            max_features=500
        )
        
        result = pipeline.estimate_motion(img1, img2)
        
        assert result['success']
        assert 'translation' in result
        assert 'rotation' in result
        assert 'rotation_matrix' in result
        assert 'pipeline_info' in result
        assert result['num_inliers'] > 0
    
    def test_estimate_motion_with_visualization(self, sample_image_pair):
        """Test motion estimation with visualization data."""
        img1, img2 = sample_image_pair
        
        pipeline = MotionEstimationPipeline()
        result = pipeline.estimate_motion(img1, img2, visualize=True)
        
        assert 'image1' in result
        assert 'image2' in result
        assert 'keypoints1' in result
        assert 'keypoints2' in result
        assert 'matches' in result
    
    def test_process_image_sequence(self, sample_image_pair):
        """Test processing image sequence."""
        img1, img2 = sample_image_pair
        img3 = np.roll(img2, 20, axis=1)
        
        pipeline = MotionEstimationPipeline(max_features=300)
        results = pipeline.process_image_sequence([img1, img2, img3])
        
        assert len(results) == 2  # 3 images = 2 pairs
        assert all(r['success'] for r in results)
        assert results[0]['frame_index'] == 0
        assert results[1]['frame_index'] == 1
    
    def test_process_image_sequence_insufficient(self):
        """Test sequence processing with insufficient images."""
        pipeline = MotionEstimationPipeline()
        
        with pytest.raises(ValueError):
            pipeline.process_image_sequence([np.zeros((100, 100))])
    
    def test_update_camera_calibration(self):
        """Test updating camera calibration."""
        pipeline = MotionEstimationPipeline()
        
        camera_params = {
            'fx': 800.0,
            'fy': 800.0,
            'cx': 320.0,
            'cy': 240.0
        }
        
        pipeline.update_camera_calibration(camera_params=camera_params)
        
        assert pipeline.camera_calibration.fx == 800.0
        assert not pipeline.camera_calibration.is_generic()
    
    def test_pipeline_with_custom_calibration(self, sample_image_pair):
        """Test pipeline with custom camera calibration."""
        img1, img2 = sample_image_pair
        
        camera_params = {
            'fx': 600.0,
            'fy': 600.0,
            'cx': 240.0,
            'cy': 240.0
        }
        
        pipeline = MotionEstimationPipeline(
            camera_params=camera_params,
            max_features=300
        )
        
        result = pipeline.estimate_motion(img1, img2)
        
        assert result['success']
        assert result['K'][0, 0] == 600.0
    
    def test_pipeline_repr(self):
        """Test string representation."""
        pipeline = MotionEstimationPipeline()
        repr_str = repr(pipeline)
        
        assert "MotionEstimationPipeline" in repr_str
        assert "feature_extractor" in repr_str


class TestPipelineIntegration:
    """Integration tests for the full pipeline."""
    
    def test_end_to_end_sift(self, sample_image_pair):
        """Test end-to-end pipeline with SIFT."""
        img1, img2 = sample_image_pair
        
        pipeline = MotionEstimationPipeline(
            feature_extractor="sift",
            matcher_type="flann"
        )
        
        result = pipeline.estimate_motion(img1, img2, visualize=True)
        
        assert result['success']
        assert result['pipeline_info']['feature_extractor'] == "sift"
        assert result['num_inliers'] >= 8
    
    def test_end_to_end_orb(self, sample_image_pair):
        """Test end-to-end pipeline with ORB."""
        img1, img2 = sample_image_pair
        
        pipeline = MotionEstimationPipeline(
            feature_extractor="orb",
            matcher_type="brute_force",
            max_features=1000
        )
        
        result = pipeline.estimate_motion(img1, img2)
        
        assert result['success']
        assert result['pipeline_info']['feature_extractor'] == "orb"

