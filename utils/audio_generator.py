"""
Audio Generation using OpenAI Text-to-Speech API
Handles audio generation for video scripts
"""

import os
import openai
from pathlib import Path
import subprocess

class AudioGenerator:
    def __init__(self, api_key):
        """
        Initialize AudioGenerator with OpenAI API key
        
        Args:
            api_key (str): OpenAI API key
        """
        self.api_key = api_key
        if api_key:
            openai.api_key = api_key
        else:
            raise ValueError("OpenAI API key is required")
    
    def generate_speech(self, text, voice="alloy", model="tts-1", output_path="generated_audio.mp3"):
        """
        Generate speech from text using OpenAI TTS
        
        Args:
            text (str): Text to convert to speech
            voice (str): Voice to use ("alloy", "echo", "fable", "onyx", "nova", "shimmer")
            model (str): TTS model to use ("tts-1" or "tts-1-hd")
            output_path (str): Path to save the generated audio
        
        Returns:
            str: Path to generated audio file if successful, None if failed
        """
        try:
            print(f"🎵 Generating audio...")
            print(f"Text: {text[:100]}{'...' if len(text) > 100 else ''}")
            print(f"Voice: {voice}")
            print(f"Model: {model}")
            
            # Validate text length (OpenAI has a 4096 character limit)
            if len(text) > 4096:
                print("⚠️ Text is too long. Truncating to 4096 characters.")
                text = text[:4096]
            
            # Generate speech
            response = openai.audio.speech.create(
                model=model,
                voice=voice,
                input=text,
                response_format="mp3"
            )
            
            # Save to file
            with open(output_path, 'wb') as f:
                f.write(response.content)
            
            if os.path.exists(output_path):
                print(f"✅ Audio generated successfully: {output_path}")
                
                # Get audio duration
                duration = self.get_audio_duration(output_path)
                if duration:
                    print(f"   Duration: {duration:.2f} seconds")
                
                return output_path
            else:
                print("❌ Failed to save audio file")
                return None
                
        except Exception as e:
            print(f"❌ Error generating audio: {str(e)}")
            return None
    
    def get_audio_duration(self, audio_path):
        """
        Get duration of audio file using ffprobe
        
        Args:
            audio_path (str): Path to audio file
        
        Returns:
            float: Duration in seconds, None if failed
        """
        try:
            cmd = [
                'ffprobe',
                '-v', 'quiet',
                '-show_entries', 'format=duration',
                '-of', 'default=noprint_wrappers=1:nokey=1',
                audio_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                duration = float(result.stdout.strip())
                return duration
            else:
                print(f"⚠️ Could not get audio duration: {result.stderr}")
                return None
                
        except Exception as e:
            print(f"⚠️ Error getting audio duration: {str(e)}")
            return None
    
    def validate_script(self, text, max_duration=25):
        """
        Validate script for video generation
        
        Args:
            text (str): Script text
            max_duration (float): Maximum duration in seconds
        
        Returns:
            dict: Validation results
        """
        # Estimate duration (average speaking rate: 150-160 words per minute)
        words = len(text.split())
        estimated_duration = (words / 150) * 60  # Convert to seconds
        
        validation = {
            'text': text,
            'word_count': words,
            'character_count': len(text),
            'estimated_duration': estimated_duration,
            'is_valid': True,
            'warnings': [],
            'errors': []
        }
        
        # Check character limit
        if len(text) > 4096:
            validation['errors'].append(f"Text too long: {len(text)} characters (max: 4096)")
            validation['is_valid'] = False
        
        # Check estimated duration
        if estimated_duration > max_duration:
            validation['warnings'].append(f"Estimated duration {estimated_duration:.1f}s exceeds {max_duration}s")
        
        # Check if text is empty
        if not text.strip():
            validation['errors'].append("Text is empty")
            validation['is_valid'] = False
        
        print(f"📝 Script Validation:")
        print(f"   Words: {words}")
        print(f"   Characters: {len(text)}")
        print(f"   Estimated duration: {estimated_duration:.1f} seconds")
        
        if validation['warnings']:
            for warning in validation['warnings']:
                print(f"   ⚠️ {warning}")
        
        if validation['errors']:
            for error in validation['errors']:
                print(f"   ❌ {error}")
        
        if validation['is_valid']:
            print("   ✅ Script validation passed")
        
        return validation
    
    def optimize_script_for_video(self, text, target_duration=20):
        """
        Optimize script for video duration
        
        Args:
            text (str): Original script
            target_duration (float): Target duration in seconds
        
        Returns:
            str: Optimized script
        """
        validation = self.validate_script(text, target_duration)
        
        if validation['estimated_duration'] <= target_duration:
            return text
        
        # Calculate target word count
        target_words = int((target_duration / 60) * 150)
        words = text.split()
        
        if len(words) > target_words:
            print(f"🔄 Optimizing script: {len(words)} → {target_words} words")
            
            # Try to trim from the end first
            optimized_text = ' '.join(words[:target_words])
            
            # Ensure it ends with proper punctuation
            if not optimized_text.endswith(('.', '!', '?')):
                # Find the last sentence boundary
                for i in range(len(optimized_text) - 1, -1, -1):
                    if optimized_text[i] in '.!?':
                        optimized_text = optimized_text[:i + 1]
                        break
            
            print(f"✅ Script optimized to {len(optimized_text.split())} words")
            return optimized_text
        
        return text
    
    def get_available_voices(self):
        """
        Get list of available voices
        
        Returns:
            list: Available voice names with descriptions
        """
        voices = [
            {"name": "alloy", "description": "Neutral, balanced voice"},
            {"name": "echo", "description": "Male voice, calm and steady"},
            {"name": "fable", "description": "Expressive, storytelling voice"},
            {"name": "onyx", "description": "Deep, authoritative male voice"},
            {"name": "nova", "description": "Youthful, energetic female voice"},
            {"name": "shimmer", "description": "Soft, gentle female voice"}
        ]
        
        print("🎤 Available voices:")
        for voice in voices:
            print(f"   {voice['name']}: {voice['description']}")
        
        return voices

# Example usage function
def example_audio_generation():
    """Example usage of AudioGenerator"""
    # Initialize with API key (replace with actual key)
    api_key = "your-openai-api-key-here"
    generator = AudioGenerator(api_key)
    
    # Sample script
    script = """
    Hi there! Looking for the perfect outfit?
    This amazing dress is comfortable, stylish, and perfect for any occasion.
    Made with premium materials and designed for modern women.
    Visit our store now and get 20% off your first order!
    Don't miss out - shop today!
    """
    
    # Validate script
    validation = generator.validate_script(script)
    
    # Optimize if needed
    optimized_script = generator.optimize_script_for_video(script, target_duration=20)
    
    # Generate audio
    audio_path = generator.generate_speech(
        text=optimized_script,
        voice="nova",  # Young female voice for fashion content
        output_path="promo_audio.mp3"
    )
    
    if audio_path:
        print(f"✅ Audio generation completed: {audio_path}")
    else:
        print("❌ Audio generation failed")

if __name__ == "__main__":
    example_audio_generation()
