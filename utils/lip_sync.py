"""
Lip Sync Utilities using Wav2Lip
Handles lip synchronization for video generation
"""

import os
import subprocess
import cv2
import numpy as np
from pathlib import Path

class LipSyncer:
    def __init__(self, wav2lip_path="/content/Wav2Lip"):
        self.wav2lip_path = wav2lip_path
        self.checkpoint_path = os.path.join(wav2lip_path, "checkpoints", "wav2lip_gan.pth")
        self.setup_environment()
    
    def setup_environment(self):
        """Setup the Wav2Lip environment"""
        if os.path.exists(self.wav2lip_path):
            print(f"✅ Wav2Lip environment ready at {self.wav2lip_path}")
        else:
            print(f"❌ Wav2Lip not found at {self.wav2lip_path}")
        
        if os.path.exists(self.checkpoint_path):
            print(f"✅ Wav2Lip checkpoint ready")
        else:
            print(f"❌ Wav2Lip checkpoint not found at {self.checkpoint_path}")
    
    def validate_inputs(self, video_path, audio_path):
        """Validate input files"""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Check video format
        valid_video_formats = ['.mp4', '.avi', '.mov', '.mkv']
        video_ext = Path(video_path).suffix.lower()
        if video_ext not in valid_video_formats:
            raise ValueError(f"Invalid video format: {video_ext}. Supported: {valid_video_formats}")
        
        # Check audio format
        valid_audio_formats = ['.wav', '.mp3', '.m4a', '.aac']
        audio_ext = Path(audio_path).suffix.lower()
        if audio_ext not in valid_audio_formats:
            raise ValueError(f"Invalid audio format: {audio_ext}. Supported: {valid_audio_formats}")
        
        print("✅ Input validation passed")
    
    def get_media_duration(self, file_path):
        """Get duration of media file using ffprobe"""
        try:
            cmd = [
                'ffprobe',
                '-v', 'quiet',
                '-show_entries', 'format=duration',
                '-of', 'default=noprint_wrappers=1:nokey=1',
                file_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                duration = float(result.stdout.strip())
                return duration
            else:
                print(f"⚠️ Could not get duration for {file_path}: {result.stderr}")
                return None
                
        except Exception as e:
            print(f"⚠️ Error getting duration: {str(e)}")
            return None
    
    def sync_audio_video_duration(self, video_path, audio_path, output_video="synced_video.mp4"):
        """
        Sync audio and video durations by trimming the longer one
        
        Args:
            video_path (str): Path to video file
            audio_path (str): Path to audio file
            output_video (str): Path for output video
        
        Returns:
            tuple: (synced_video_path, synced_audio_path)
        """
        try:
            video_duration = self.get_media_duration(video_path)
            audio_duration = self.get_media_duration(audio_path)
            
            if not video_duration or not audio_duration:
                print("❌ Could not get media durations")
                return video_path, audio_path
            
            print(f"📏 Video duration: {video_duration:.2f}s")
            print(f"📏 Audio duration: {audio_duration:.2f}s")
            
            # Use the shorter duration
            target_duration = min(video_duration, audio_duration)
            print(f"🎯 Target duration: {target_duration:.2f}s")
            
            # Trim video if needed
            if video_duration > target_duration:
                print("✂️ Trimming video...")
                cmd = [
                    'ffmpeg', '-y',
                    '-i', video_path,
                    '-t', str(target_duration),
                    '-c', 'copy',
                    output_video
                ]
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode == 0:
                    video_path = output_video
                    print(f"✅ Video trimmed: {output_video}")
                else:
                    print(f"⚠️ Video trimming failed: {result.stderr}")
            
            # Trim audio if needed
            if audio_duration > target_duration:
                print("✂️ Trimming audio...")
                output_audio = "synced_audio.mp3"
                cmd = [
                    'ffmpeg', '-y',
                    '-i', audio_path,
                    '-t', str(target_duration),
                    '-c', 'copy',
                    output_audio
                ]
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode == 0:
                    audio_path = output_audio
                    print(f"✅ Audio trimmed: {output_audio}")
                else:
                    print(f"⚠️ Audio trimming failed: {result.stderr}")
            
            return video_path, audio_path
            
        except Exception as e:
            print(f"❌ Error syncing durations: {str(e)}")
            return video_path, audio_path
    
    def apply_lip_sync(self, video_path, audio_path, output_path="lip_synced.mp4", 
                      quality="fast", face_detect_batch=16):
        """
        Apply lip sync using Wav2Lip
        
        Args:
            video_path (str): Path to input video
            audio_path (str): Path to input audio
            output_path (str): Path for output video
            quality (str): "fast" or "improved" (affects processing time)
            face_detect_batch (int): Batch size for face detection
        
        Returns:
            str: Path to output video if successful, None if failed
        """
        try:
            print(f"👄 Starting lip sync...")
            print(f"Video: {video_path}")
            print(f"Audio: {audio_path}")
            print(f"Output: {output_path}")
            
            # Validate inputs
            self.validate_inputs(video_path, audio_path)
            
            # Sync durations
            synced_video, synced_audio = self.sync_audio_video_duration(video_path, audio_path)
            
            # Change to Wav2Lip directory
            original_dir = os.getcwd()
            os.chdir(self.wav2lip_path)
            
            # Build command
            cmd_parts = [
                "python", "inference.py",
                "--checkpoint_path", self.checkpoint_path,
                "--face", synced_video,
                "--audio", synced_audio,
                "--outfile", output_path
            ]
            
            # Add quality settings
            if quality == "improved":
                cmd_parts.extend(["--smooth", "--no_segmentation"])
            
            # Add batch size for face detection
            cmd_parts.extend(["--face_det_batch_size", str(face_detect_batch)])
            
            cmd = " ".join(cmd_parts)
            print(f"Executing: {cmd}")
            
            # Execute lip sync
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            
            # Change back to original directory
            os.chdir(original_dir)
            
            # Check result
            if os.path.exists(output_path):
                print(f"✅ Lip sync completed successfully: {output_path}")
                
                # Verify output
                output_duration = self.get_media_duration(output_path)
                if output_duration:
                    print(f"   Output duration: {output_duration:.2f}s")
                
                return output_path
            else:
                print(f"❌ Lip sync failed!")
                print(f"STDOUT: {result.stdout}")
                print(f"STDERR: {result.stderr}")
                return None
                
        except Exception as e:
            print(f"❌ Error during lip sync: {str(e)}")
            return None
    
    def preview_face_detection(self, video_path, frame_number=0):
        """
        Preview face detection on a specific frame
        
        Args:
            video_path (str): Path to video file
            frame_number (int): Frame number to analyze (0 = first frame)
        
        Returns:
            bool: True if faces detected, False otherwise
        """
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"❌ Could not open video: {video_path}")
                return False
            
            # Go to specific frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                print(f"❌ Could not read frame {frame_number}")
                return False
            
            # Simple face detection using OpenCV
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) > 0:
                print(f"✅ Detected {len(faces)} face(s) in frame {frame_number}")
                return True
            else:
                print(f"⚠️ No faces detected in frame {frame_number}")
                return False
                
        except Exception as e:
            print(f"❌ Error in face detection preview: {str(e)}")
            return False
    
    def enhance_video_quality(self, video_path, output_path="enhanced_video.mp4"):
        """
        Enhance video quality using ffmpeg
        
        Args:
            video_path (str): Path to input video
            output_path (str): Path for enhanced output video
        
        Returns:
            str: Path to enhanced video if successful, original path if failed
        """
        try:
            print("🎨 Enhancing video quality...")
            
            cmd = [
                'ffmpeg', '-y',
                '-i', video_path,
                '-vf', 'unsharp=5:5:1.0:5:5:0.0',  # Sharpen filter
                '-c:v', 'libx264',
                '-crf', '18',  # High quality
                '-preset', 'slow',
                '-c:a', 'aac',
                '-b:a', '128k',
                output_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0 and os.path.exists(output_path):
                print(f"✅ Video enhanced: {output_path}")
                return output_path
            else:
                print(f"⚠️ Video enhancement failed: {result.stderr}")
                return video_path
                
        except Exception as e:
            print(f"⚠️ Error enhancing video: {str(e)}")
            return video_path

# Example usage function
def example_lip_sync():
    """Example usage of LipSyncer"""
    syncer = LipSyncer()
    
    # Paths (replace with actual paths)
    video_file = "path/to/face_swapped_video.mp4"
    audio_file = "path/to/generated_audio.mp3"
    output_file = "lip_synced_final.mp4"
    
    # Preview face detection
    syncer.preview_face_detection(video_file, frame_number=10)
    
    # Apply lip sync
    result = syncer.apply_lip_sync(video_file, audio_file, output_file, quality="fast")
    
    if result:
        # Enhance video quality
        enhanced = syncer.enhance_video_quality(result, "final_enhanced.mp4")
        print(f"✅ Final video ready: {enhanced}")
    else:
        print("❌ Lip sync failed")

if __name__ == "__main__":
    example_lip_sync()
