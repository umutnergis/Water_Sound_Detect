#!/usr/bin/env python3

import time
import numpy as np
import wave
from pathlib import Path
from datetime import datetime
import threading
from collections import deque
import subprocess
import pyaudio

# Audio parameters - make_mels.py ile uyumlu
SAMPLE_RATE = 16000  # 16kHz (make_mels.py SR = 16_000)
RECORD_DURATION = 10
BITS_PER_SAMPLE = 16
CHANNELS = 1

class FastAudioRecorder:
    def __init__(self):
        self.output_dir = Path("recordings")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print("Initializing I2S INMP441 microphone...")
        try:
            # PyAudio setup for I2S
            self.audio = pyaudio.PyAudio()
            
            # I2S parameters (Google Voice HAT gereksinimlerine göre)
            self.i2s_format = pyaudio.paInt32  # 32-bit (tek desteklenen)
            self.i2s_channels = 2  # Stereo (zorunlu)
            self.i2s_rate = 48000  # 48kHz (zorunlu)
            self.chunk_size = 1024
            self.gain_boost = 6.0  # Ses artırma
            
            # I2S cihazını bul
            self.device_index = self.find_i2s_device()
            if self.device_index is None:
                print("I2S cihaz bulunamadı, varsayılan kullanılacak")
                self.device_index = 0
                
            print(f"INMP441 initialized successfully (device {self.device_index})")
            
        except Exception as e:
            print(f"Error initializing INMP441: {e}")
            raise
        
        # Buffer for fast sampling
        self.sample_buffer = deque(maxlen=SAMPLE_RATE * RECORD_DURATION * 2)
        self.sampling = False
        
    def find_i2s_device(self):
        """I2S cihazını bul"""
        for i in range(self.audio.get_device_count()):
            info = self.audio.get_device_info_by_index(i)
            if ("googlevoice" in info['name'].lower() or 
                "voicehat" in info['name'].lower() or
                "bcm2835" in info['name'].lower()) and info['maxInputChannels'] > 0:
                print(f"I2S cihaz bulundu: {info['name']} (Index: {i})")
                return i
        return None
    
    def fast_sample_thread(self):
        """I2S'den sürekli hızlı örnekleme"""
        try:
            # I2S akışını başlat
            stream = self.audio.open(
                format=self.i2s_format,
                channels=self.i2s_channels,
                rate=self.i2s_rate,
                input=True,
                input_device_index=self.device_index,
                frames_per_buffer=self.chunk_size
            )
            
            # Downsampling oranı (48kHz -> 16kHz)
            downsample_ratio = self.i2s_rate // SAMPLE_RATE  # 3
            sample_counter = 0
            
            while self.sampling:
                try:
                    # I2S verisi oku
                    data = stream.read(self.chunk_size, exception_on_overflow=False)
                    
                    # 32-bit stereo veriyi işle
                    audio_array = np.frombuffer(data, dtype=np.int32)
                    
                    # Sol kanalı çıkart (INMP441 sol kanalda)
                    left_channel = audio_array[0::2]
                    
                    # Ses seviyesini artır
                    left_channel = left_channel.astype(np.float32)
                    left_channel *= self.gain_boost
                    left_channel = np.clip(left_channel, -2147483648, 2147483647)
                    
                    # 32-bit'den 16-bit'e dönüştür
                    left_channel = (left_channel / 65536).astype(np.int16)
                    
                    # Downsampling (48kHz -> 16kHz)
                    for sample in left_channel:
                        if sample_counter % downsample_ratio == 0:
                            self.sample_buffer.append(int(sample))
                        sample_counter += 1
                    
                except Exception as e:
                    print(f"I2S sampling error: {e}")
                    time.sleep(0.001)
            
            # Akışı kapat
            stream.stop_stream()
            stream.close()
            
        except Exception as e:
            print(f"I2S stream error: {e}")
    
    def record_audio(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"recording_{timestamp}.wav"
        filepath = self.output_dir / filename
        
        print(f"Recording {filename}...")
        
        # Start fast sampling
        self.sampling = True
        self.sample_buffer.clear()
        
        sample_thread = threading.Thread(target=self.fast_sample_thread)
        sample_thread.daemon = True
        sample_thread.start()
        
        # Wait and collect samples
        start_time = time.time()
        target_samples = SAMPLE_RATE * RECORD_DURATION
        
        # Give some time to fill buffer
        time.sleep(0.5)
        
        collected_samples = []
        last_progress = 0
        
        while len(collected_samples) < target_samples:
            current_time = time.time()
            elapsed = current_time - start_time
            
            # Collect available samples
            while len(self.sample_buffer) > 0 and len(collected_samples) < target_samples:
                collected_samples.append(self.sample_buffer.popleft())
            
            # Show progress
            progress = int(elapsed)
            if progress > last_progress and progress <= RECORD_DURATION:
                buffer_size = len(self.sample_buffer)
                collected_count = len(collected_samples)
                print(f"Recording... {progress}s/{RECORD_DURATION}s (Buffer: {buffer_size}, Collected: {collected_count})")
                last_progress = progress
            
            # Timeout protection
            if elapsed > RECORD_DURATION + 2:
                print("Recording timeout, saving what we have...")
                break
                
            time.sleep(0.01)
        
        # Stop sampling
        self.sampling = False
        
        # Convert to numpy array
        if len(collected_samples) < target_samples:
            # Pad with zeros if needed
            print(f"Warning: Only collected {len(collected_samples)} samples, padding to {target_samples}")
            collected_samples.extend([0] * (target_samples - len(collected_samples)))
        elif len(collected_samples) > target_samples:
            # Trim if too many
            collected_samples = collected_samples[:target_samples]
        
        audio_data = np.array(collected_samples, dtype=np.int16)
        
        # Save file
        try:
            with wave.open(str(filepath), 'wb') as wav_file:
                wav_file.setnchannels(CHANNELS)
                wav_file.setsampwidth(BITS_PER_SAMPLE // 8)
                wav_file.setframerate(SAMPLE_RATE)
                wav_file.writeframes(audio_data.tobytes())
            
            actual_duration = time.time() - start_time
            print(f"Saved: {filename} (took {actual_duration:.1f}s, {len(audio_data)} samples)")
            
            # Ses seviyesi kontrolü
            max_val = np.max(np.abs(audio_data))
            avg_val = np.mean(np.abs(audio_data))
            print(f"Ses seviyesi - Max: {max_val}/32767, Ortalama: {avg_val:.0f}")
            
            # Process with mel-spectrogram script
            self.process_recording(filepath)
            
        except Exception as e:
            print(f"Error saving file: {e}")
            return None
        
        return filepath
    
    def process_recording(self, wav_filepath):
        """Process the recorded wav file with mel-spectrogram script and prediction"""
        try:
            # Step 1: Generate mel-spectrograms
            cmd1 = [
                "python", "make_mels.py", 
                "--wav", str(wav_filepath),
                "--out", "tmp_segments"
            ]
            
            print(f"Processing: {' '.join(cmd1)}")
            
            result1 = subprocess.run(cmd1, 
                                   capture_output=True, 
                                   text=True, 
                                   cwd=str(wav_filepath.parent.parent))
            
            if result1.returncode == 0:
                print(f"✓ Mel-spectrogram processing completed for {wav_filepath.name}")
                if result1.stdout:
                    print(f"Output: {result1.stdout.strip()}")
                
                # Step 2: Run prediction
                self.run_prediction()
                    
            else:
                print(f"✗ Error processing {wav_filepath.name}")
                if result1.stderr:
                    print(f"Error: {result1.stderr.strip()}")
                    
        except Exception as e:
            print(f"Error running mel-spectrogram script: {e}")
    
    def run_prediction(self):
        """Run prediction on generated segments"""
        try:
            cmd2 = [
                "python", "predict.py",
                "--ckpt", "best_efficientnet_lite0.pth",
                "--input", "tmp_segments",
                "--device", "cpu"
            ]
            
            print(f"Predicting: {' '.join(cmd2)}")
            
            result2 = subprocess.run(cmd2, 
                                   capture_output=True, 
                                   text=True)
            
            if result2.returncode == 0:
                print("✓ Prediction completed")
                
                # Parse prediction results
                self.analyze_predictions(result2.stdout)
                    
            else:
                print("✗ Error during prediction")
                if result2.stderr:
                    print(f"Prediction error: {result2.stderr.strip()}")
                    
        except Exception as e:
            print(f"Error running prediction script: {e}")
    
    def analyze_predictions(self, prediction_output):
        """Analyze prediction results for water detection"""
        try:
            lines = prediction_output.strip().split('\n')
            hw_count = 0
            total_predictions = 0
            
            for line in lines:
                line = line.strip()
                if line and not line.startswith('Processing') and not line.startswith('Loading'):
                    # Count predictions (assuming output format contains predictions)
                    if 'hw' in line.lower():
                        hw_count += 1
                    total_predictions += 1
            
            if total_predictions > 0:
                hw_percentage = (hw_count / total_predictions) * 100
                print(f"Prediction results: {hw_count}/{total_predictions} segments = {hw_percentage:.1f}% hw")
                
                if hw_percentage >= 60:
                    print("🌊 SU ALGILANDI! (Water detected!)")
                else:
                    print(f"Su algılanmadı (Water not detected - {hw_percentage:.1f}% hw)")
            else:
                print("No predictions found in output")
                
        except Exception as e:
            print(f"Error analyzing predictions: {e}")
            print(f"Raw output: {prediction_output}")
    
    def cleanup(self):
        """Kaynakları temizle"""
        self.sampling = False
        time.sleep(0.5) 
        self.audio.terminate()
    
    def run(self):
        print("Fast I2S audio recorder started. Recording 10-second files continuously...")
        print(f"Sample rate: {SAMPLE_RATE}Hz (compatible with make_mels.py)")
        
        try:
            while True:
                try:
                    self.record_audio()
                    print("Pausing briefly before next recording...")
                    time.sleep(0.5)
                except KeyboardInterrupt:
                    print("\nStopped by user")
                    break
                except Exception as e:
                    print(f"Error: {e}")
                    time.sleep(1)
        finally:
            self.cleanup()

if __name__ == "__main__":
    recorder = FastAudioRecorder()
    recorder.run()