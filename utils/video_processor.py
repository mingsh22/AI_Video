"""
Video Processing Utilities
Main orchestrator for the AI video generation pipeline
"""

import os
import time
from pathlib import Path
from typing import Optional, Dict, Any

try:
    from .face_swap import FaceSwapper
    from .audio_generator import AudioGenerator
    from .lip_sync import LipSyncer
except ImportError:
    # For direct execution
    import sys
    sys.path.append(os.path.dirname(__file__))
    from face_swap import FaceSwapper
    from audio_generator import AudioGenerator
    from lip_sync import LipSyncer

class VideoProcessor:
    def __init__(self, openai_api_key: str, 
                 facefusion_path: str = "/content/facefusion",
                 wav2lip_path: str = "/content/Wav2Lip"):
        """
        Initialize VideoProcessor with required components
        
        Args:
            openai_api_key (str): OpenAI API key for TTS
            facefusion_path (str): Path to FaceFusion installation
            wav2lip_path (str): Path to Wav2Lip installation
        """
        self.openai_api_key = openai_api_key
        
        # Initialize components
        self.audio_generator = AudioGenerator(openai_api_key)
        self.face_swapper = FaceSwapper(facefusion_path)
        self.lip_syncer = LipSyncer(wav2lip_path)
        
        # Processing settings
        self.settings = {
            'face_swap_quality': 'balanced',     # 'fast', 'balanced', 'quality'
            'face_enhancer': 'gfpgan',          # 'gfpgan', 'codeformer', 'restoreformer'
            'face_detector': 'retinaface',      # 'retinaface', 'yunet'
            'lip_sync_quality': 'fast',         # 'fast', 'improved'
            'audio_voice': 'nova',              # OpenAI TTS voice
            'target_duration': 25,              # Target video duration in seconds
            'enhance_output': False             # Whether to enhance final video
        }
        
        print("🎬 VideoProcessor initialized with FaceFusion 3!")
    
    def update_settings(self, **kwargs):
        """Update processing settings"""
        for key, value in kwargs.items():
            if key in self.settings:
                self.settings[key] = value
                print(f"✅ Updated {key}: {value}")
            else:
                print(f"⚠️ Unknown setting: {key}")
    
    def validate_inputs(self, template_video: str, face_image: str, script: str) -> Dict[str, Any]:
        """
        Validate all inputs before processing
        
        Args:
            template_video (str): Path to template video
            face_image (str): Path to face image
            script (str): Script text
        
        Returns:
            dict: Validation results
        """
        validation = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'info': {}
        }
        
        print("🔍 Validating inputs...")
        
        # Check template video
        if not os.path.exists(template_video):
            validation['errors'].append(f"Template video not found: {template_video}")
            validation['is_valid'] = False
        else:
            video_info = self.face_swapper.get_video_info(template_video)
            if video_info:
                validation['info']['video'] = video_info
                
                # Check video duration
                if video_info['duration'] > 35:
                    validation['warnings'].append(f"Video is {video_info['duration']:.1f}s long (recommended: <30s)")
                
                # Check video resolution
                if video_info['width'] < 480 or video_info['height'] < 640:
                    validation['warnings'].append(f"Low resolution: {video_info['width']}x{video_info['height']}")
        
        # Check face image
        if not os.path.exists(face_image):
            validation['errors'].append(f"Face image not found: {face_image}")
            validation['is_valid'] = False
        else:
            # Test face detection
            face_analysis = self.face_swapper.analyze_faces(face_image)
            if not face_analysis['success']:
                validation['warnings'].append("Face analysis failed - check image quality")
        
        # Validate script
        script_validation = self.audio_generator.validate_script(script, self.settings['target_duration'])
        validation['info']['script'] = script_validation
        
        if not script_validation['is_valid']:
            validation['errors'].extend(script_validation['errors'])
            validation['is_valid'] = False
        
        validation['warnings'].extend(script_validation['warnings'])
        
        # Summary
        if validation['is_valid']:
            print("✅ All inputs validated successfully")
        else:
            print("❌ Input validation failed:")
            for error in validation['errors']:
                print(f"   • {error}")
        
        if validation['warnings']:
            print("⚠️ Warnings:")
            for warning in validation['warnings']:
                print(f"   • {warning}")
        
        return validation
    
    def process_video(self, template_video: str, face_image: str, script: str, 
                     output_dir: str = "./output") -> Optional[str]:
        """
        Complete video processing pipeline
        
        Args:
            template_video (str): Path to template video
            face_image (str): Path to face image for swapping
            script (str): Script text for audio generation
            output_dir (str): Directory to save output files
        
        Returns:
            str: Path to final video if successful, None if failed
        """
        start_time = time.time()
        
        print("🎬 Starting AI Video Generation Pipeline")
        print("=" * 50)
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Validate inputs
        validation = self.validate_inputs(template_video, face_image, script)
        if not validation['is_valid']:
            print("❌ Cannot proceed due to validation errors")
            return None
        
        try:
            # Step 1: Generate audio from script
            print("\n📢 Step 1: Generating audio...")
            
            # Optimize script for target duration
            optimized_script = self.audio_generator.optimize_script_for_video(
                script, self.settings['target_duration']
            )
            
            audio_path = os.path.join(output_dir, "generated_audio.mp3")
            audio_result = self.audio_generator.generate_speech(
                text=optimized_script,
                voice=self.settings['audio_voice'],
                output_path=audio_path
            )
            
            if not audio_result:
                print("❌ Audio generation failed")
                return None
            
            # Step 2: Face swap
            print("\n🔄 Step 2: Performing face swap...")
            
            face_swapped_path = os.path.join(output_dir, "face_swapped.mp4")
            swap_result = self.face_swapper.swap_face(
                source_img_path=face_image,
                target_video_path=template_video,
                output_path=face_swapped_path,
                face_enhancer=self.settings['face_enhancer'],
                face_detector=self.settings['face_detector'],
                quality=self.settings['face_swap_quality']
            )
            
            if not swap_result:
                print("❌ Face swap failed")
                return None
            
            # Step 3: Lip sync
            print("\n👄 Step 3: Applying lip sync...")
            
            lip_synced_path = os.path.join(output_dir, "lip_synced.mp4")
            sync_result = self.lip_syncer.apply_lip_sync(
                video_path=swap_result,
                audio_path=audio_result,
                output_path=lip_synced_path,
                quality=self.settings['lip_sync_quality']
            )
            
            if not sync_result:
                print("❌ Lip sync failed")
                return None
            
            # Step 4: Optional enhancement
            final_video_path = sync_result
            
            if self.settings['enhance_output']:
                print("\n🎨 Step 4: Enhancing video quality...")
                enhanced_path = os.path.join(output_dir, "final_enhanced.mp4")
                enhanced_result = self.lip_syncer.enhance_video_quality(
                    sync_result, enhanced_path
                )
                if enhanced_result != sync_result:
                    final_video_path = enhanced_result
            
            # Success!
            end_time = time.time()
            processing_time = end_time - start_time
            
            print("\n🎉 Video Generation Complete!")
            print("=" * 50)
            print(f"✅ Final video: {final_video_path}")
            print(f"⏱️ Processing time: {processing_time/60:.1f} minutes")
            
            # Get final video info
            final_info = self.face_swapper.get_video_info(final_video_path)
            if final_info:
                print(f"📹 Final video duration: {final_info['duration']:.1f} seconds")
                print(f"📹 Final video resolution: {final_info['width']}x{final_info['height']}")
            
            return final_video_path
            
        except Exception as e:
            print(f"❌ Error in video processing pipeline: {str(e)}")
            return None
    
    def create_preview(self, template_video: str, face_image: str, 
                      output_path: str = "preview.jpg") -> Optional[str]:
        """
        Create a preview image showing face swap result
        
        Args:
            template_video (str): Path to template video
            face_image (str): Path to face image
            output_path (str): Path for preview image
        
        Returns:
            str: Path to preview image if successful, None if failed
        """
        try:
            print("👁️ Creating preview...")
            
            # This would require additional implementation
            # For now, just validate that face detection works
            face_analysis = self.face_swapper.analyze_faces(face_image)
            video_faces = self.lip_syncer.preview_face_detection(template_video)
            
            if face_analysis['success'] and video_faces:
                print("✅ Preview validation passed - faces detected in both inputs")
                return "preview_validated"
            else:
                print("⚠️ Preview validation warning - check face detection")
                return None
                
        except Exception as e:
            print(f"❌ Error creating preview: {str(e)}")
            return None
    
    def get_processing_estimate(self, template_video: str) -> Dict[str, float]:
        """
        Estimate processing time based on video properties
        
        Args:
            template_video (str): Path to template video
        
        Returns:
            dict: Time estimates for each step
        """
        try:
            video_info = self.face_swapper.get_video_info(template_video)
            if not video_info:
                return {}
            
            duration = video_info['duration']
            frame_count = video_info['frame_count']
            
            # Rough estimates (CPU-based processing)
            estimates = {
                'audio_generation': 0.5,  # Usually fast
                'face_swap': duration * 2,  # ~2 minutes per second of video
                'lip_sync': duration * 1.5,  # ~1.5 minutes per second of video
                'enhancement': duration * 0.5 if self.settings['enhance_output'] else 0
            }
            
            estimates['total'] = sum(estimates.values())
            
            print(f"⏱️ Estimated processing time:")
            print(f"   Audio generation: {estimates['audio_generation']:.1f} minutes")
            print(f"   Face swap: {estimates['face_swap']:.1f} minutes")
            print(f"   Lip sync: {estimates['lip_sync']:.1f} minutes")
            if estimates['enhancement']:
                print(f"   Enhancement: {estimates['enhancement']:.1f} minutes")
            print(f"   Total: {estimates['total']:.1f} minutes")
            
            return estimates
            
        except Exception as e:
            print(f"⚠️ Could not estimate processing time: {str(e)}")
            return {}

# Example usage function
def example_video_processing():
    """Example usage of VideoProcessor"""
    # Configuration
    api_key = "your-openai-api-key-here"
    template_video = "path/to/template_video.mp4"
    face_image = "path/to/face_image.jpg"
    script = """
    Hi there! Looking for the perfect outfit?
    This amazing dress is comfortable, stylish, and perfect for any occasion.
    Visit our store now and get 20% off your first order!
    """
    
    # Initialize processor
    processor = VideoProcessor(api_key)
    
    # Update settings if needed
    processor.update_settings(
        face_swap_quality='quality',
        face_enhancer='gfpgan',
        face_detector='retinaface',
        audio_voice='nova',
        enhance_output=True
    )
    
    # Get time estimate
    processor.get_processing_estimate(template_video)
    
    # Create preview
    preview = processor.create_preview(template_video, face_image)
    
    # Process video
    final_video = processor.process_video(template_video, face_image, script)
    
    if final_video:
        print(f"🎉 Success! Final video: {final_video}")
    else:
        print("❌ Video processing failed")

if __name__ == "__main__":
    example_video_processing()
