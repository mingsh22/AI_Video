"""
Face Swap Utilities using FaceFusion 3
Handles face swapping operations for video generation with advanced AI models
"""

import os
import subprocess
import cv2
import numpy as np
from pathlib import Path
import json

class FaceSwapper:
    def __init__(self, facefusion_path="/content/facefusion"):
        self.facefusion_path = facefusion_path
        self.setup_environment()
    
    def setup_environment(self):
        """Setup the FaceFusion environment"""
        if os.path.exists(self.facefusion_path):
            os.chdir(self.facefusion_path)
            print(f"✅ FaceFusion environment ready at {self.facefusion_path}")
        else:
            print(f"❌ FaceFusion not found at {self.facefusion_path}")
            print("💡 Run the installation cell in the notebook first")
    
    def validate_inputs(self, source_img_path, target_video_path):
        """Validate input files"""
        if not os.path.exists(source_img_path):
            raise FileNotFoundError(f"Source image not found: {source_img_path}")
        
        if not os.path.exists(target_video_path):
            raise FileNotFoundError(f"Target video not found: {target_video_path}")
        
        # Check image format
        valid_img_formats = ['.jpg', '.jpeg', '.png', '.bmp']
        img_ext = Path(source_img_path).suffix.lower()
        if img_ext not in valid_img_formats:
            raise ValueError(f"Invalid image format: {img_ext}. Supported: {valid_img_formats}")
        
        # Check video format
        valid_video_formats = ['.mp4', '.avi', '.mov', '.mkv']
        video_ext = Path(target_video_path).suffix.lower()
        if video_ext not in valid_video_formats:
            raise ValueError(f"Invalid video format: {video_ext}. Supported: {valid_video_formats}")
        
        print("✅ Input validation passed")
    
    def swap_face(self, source_img_path, target_video_path, output_path="face_swapped.mp4", 
                  face_enhancer="gfpgan", face_detector="retinaface", quality="balanced"):
        """
        Perform face swap using FaceFusion 3
        
        Args:
            source_img_path: Path to source face image
            target_video_path: Path to target video
            output_path: Path for output video
            face_enhancer: "gfpgan", "codeformer", "restoreformer" (quality enhancement)
            face_detector: "retinaface", "yunet" (face detection model)
            quality: "fast", "balanced", "quality" (affects processing speed vs quality)
        
        Returns:
            str: Path to output video if successful, None if failed
        """
        try:
            print(f"🔄 Starting FaceFusion face swap...")
            print(f"Source: {source_img_path}")
            print(f"Target: {target_video_path}")
            print(f"Output: {output_path}")
            print(f"Quality: {quality}, Enhancer: {face_enhancer}")
            
            # Validate inputs
            self.validate_inputs(source_img_path, target_video_path)
            
            # Change to FaceFusion directory
            original_dir = os.getcwd()
            os.chdir(self.facefusion_path)
            
            # Build FaceFusion command
            cmd_parts = [
                "python", "run.py",
                "--source-path", source_img_path,
                "--target-path", target_video_path,
                "--output-path", output_path,
                "--processors", "face_swapper",
                "--face-detector-model", face_detector,
                "--face-detector-size", "640x640",
                "--execution-providers", "cuda"  # Use GPU
            ]
            
            # Add face enhancer if specified
            if face_enhancer and face_enhancer != "none":
                cmd_parts.extend(["--processors", "face_swapper", "face_enhancer"])
                cmd_parts.extend(["--face-enhancer-model", face_enhancer])
            
            # Quality settings
            if quality == "fast":
                cmd_parts.extend(["--face-detector-score", "0.5"])
                cmd_parts.extend(["--reference-face-distance", "0.8"])
            elif quality == "quality":
                cmd_parts.extend(["--face-detector-score", "0.8"])
                cmd_parts.extend(["--reference-face-distance", "0.6"])
                cmd_parts.extend(["--face-mask-blur", "0.3"])
                cmd_parts.extend(["--face-mask-padding", "0", "0", "0", "0"])
            else:  # balanced
                cmd_parts.extend(["--face-detector-score", "0.65"])
                cmd_parts.extend(["--reference-face-distance", "0.7"])
            
            cmd = " ".join(cmd_parts)
            print(f"Executing: {cmd}")
            
            # Execute face swap
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            
            # Change back to original directory
            os.chdir(original_dir)
            
            # Check result
            if os.path.exists(output_path):
                print(f"✅ FaceFusion face swap completed successfully: {output_path}")
                return output_path
            else:
                print(f"❌ FaceFusion face swap failed!")
                print(f"STDOUT: {result.stdout}")
                print(f"STDERR: {result.stderr}")
                return None
                
        except Exception as e:
            print(f"❌ Error during FaceFusion face swap: {str(e)}")
            return None
    
    def analyze_faces(self, image_path):
        """
        Analyze faces in image using FaceFusion's face analyzer
        
        Args:
            image_path (str): Path to image file
            
        Returns:
            dict: Face analysis results
        """
        try:
            original_dir = os.getcwd()
            os.chdir(self.facefusion_path)
            
            cmd = [
                "python", "run.py",
                "--source-path", image_path,
                "--processors", "face_analyser",
                "--face-detector-model", "retinaface"
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            os.chdir(original_dir)
            
            if result.returncode == 0:
                print(f"✅ Face analysis completed for {image_path}")
                return {"success": True, "output": result.stdout}
            else:
                print(f"⚠️ Face analysis failed: {result.stderr}")
                return {"success": False, "error": result.stderr}
                
        except Exception as e:
            print(f"❌ Error in face analysis: {str(e)}")
            return {"success": False, "error": str(e)}
    
    def get_available_models(self):
        """Get available models in FaceFusion"""
        models = {
            "face_enhancers": [
                {"name": "gfpgan", "description": "Good general enhancement, fast"},
                {"name": "codeformer", "description": "Better quality, slower"}, 
                {"name": "restoreformer", "description": "Best quality, slowest"}
            ],
            "face_detectors": [
                {"name": "retinaface", "description": "High accuracy, recommended"},
                {"name": "yunet", "description": "Faster, good for simple cases"}
            ],
            "quality_presets": [
                {"name": "fast", "description": "Quick processing, good quality"},
                {"name": "balanced", "description": "Balance of speed and quality"},
                {"name": "quality", "description": "Best quality, slower processing"}
            ]
        }
        
        print("🤖 Available FaceFusion models:")
        for category, model_list in models.items():
            print(f"\n{category.replace('_', ' ').title()}:")
            for model in model_list:
                print(f"   {model['name']}: {model['description']}")
        
        return models
    
    def get_video_info(self, video_path):
        """Get basic information about the video"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"❌ Could not open video: {video_path}")
                return None
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = frame_count / fps if fps > 0 else 0
            
            cap.release()
            
            info = {
                'fps': fps,
                'frame_count': frame_count,
                'width': width,
                'height': height,
                'duration': duration
            }
            
            print(f"📹 Video Info:")
            print(f"   Resolution: {width}x{height}")
            print(f"   FPS: {fps}")
            print(f"   Duration: {duration:.2f} seconds")
            print(f"   Frames: {frame_count}")
            
            return info
            
        except Exception as e:
            print(f"❌ Error getting video info: {str(e)}")
            return None

# Example usage function
def example_face_swap():
    """Example usage of FaceSwapper with FaceFusion"""
    swapper = FaceSwapper()
    
    # Paths (replace with actual paths)
    source_face = "path/to/source_face.jpg"
    target_video = "path/to/target_video.mp4"
    output_video = "face_swapped_output.mp4"
    
    # Analyze source face
    face_analysis = swapper.analyze_faces(source_face)
    
    # Get available models
    swapper.get_available_models()
    
    # Get video info
    swapper.get_video_info(target_video)
    
    # Perform face swap with high quality settings
    result = swapper.swap_face(
        source_face, 
        target_video, 
        output_video, 
        face_enhancer="gfpgan",
        quality="balanced"
    )
    
    if result:
        print(f"✅ FaceFusion face swap completed: {result}")
    else:
        print("❌ FaceFusion face swap failed")

if __name__ == "__main__":
    example_face_swap()
