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
import requests
import json
import os

try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    print("RPi.GPIO not available, GPIO features disabled")
    GPIO_AVAILABLE = False

SAMPLE_RATE = 16000  
RECORD_DURATION = 10
BITS_PER_SAMPLE = 16
CHANNELS = 1

# GPIO Configuration
GPIO_PIN = 17  # GPIO pin number (BCM numbering)
GPIO_ACTIVE_HIGH = True  # True for active high, False for active low

class FastAudioRecorder:
    def __init__(self):
        self.output_dir = Path("recordings")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # GPIO Setup
        self.gpio_initialized = False
        if GPIO_AVAILABLE:
            try:
                GPIO.setmode(GPIO.BCM)
                GPIO.setup(GPIO_PIN, GPIO.OUT)
                GPIO.output(GPIO_PIN, not GPIO_ACTIVE_HIGH)  # Start with inactive state
                self.gpio_initialized = True
                print(f"GPIO pin {GPIO_PIN} initialized successfully")
            except Exception as e:
                print(f"Error initializing GPIO: {e}")
        
        print("Initializing I2S INMP441 microphone...")
        try:
            self.audio = pyaudio.PyAudio()
            
            self.i2s_format = pyaudio.paInt32  
            self.i2s_channels = 2  
            self.i2s_rate = 48000  
            self.chunk_size = 1024
            self.gain_boost = 6.0 
            
            self.device_index = self.find_i2s_device()
            if self.device_index is None:
                print("I2S cihaz bulunamadı, varsayılan kullanılacak")
                self.device_index = 0
                
            print(f"INMP441 initialized successfully (device {self.device_index})")
            
        except Exception as e:
            print(f"Error initializing INMP441: {e}")
            raise
        
        self.sample_buffer = deque(maxlen=SAMPLE_RATE * RECORD_DURATION * 2)
        self.sampling = False
        

        self.consecutive_water_detections = 0
        self.water_detection_threshold = 2 
        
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
            stream = self.audio.open(
                format=self.i2s_format,
                channels=self.i2s_channels,
                rate=self.i2s_rate,
                input=True,
                input_device_index=self.device_index,
                frames_per_buffer=self.chunk_size
            )

            downsample_ratio = self.i2s_rate // SAMPLE_RATE  # 3
            sample_counter = 0
            
            while self.sampling:
                try:
                    data = stream.read(self.chunk_size, exception_on_overflow=False)
                    
                    audio_array = np.frombuffer(data, dtype=np.int32)
                
                    left_channel = audio_array[0::2]
                    
                    left_channel = left_channel.astype(np.float32)
                    left_channel *= self.gain_boost
                    left_channel = np.clip(left_channel, -2147483648, 2147483647)
                    
                    left_channel = (left_channel / 65536).astype(np.int16)

                    for sample in left_channel:
                        if sample_counter % downsample_ratio == 0:
                            self.sample_buffer.append(int(sample))
                        sample_counter += 1
                    
                except Exception as e:
                    print(f"I2S sampling error: {e}")
                    time.sleep(0.001)
            
            stream.stop_stream()
            stream.close()
            
        except Exception as e:
            print(f"I2S stream error: {e}")
    
    def record_audio(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"recording_{timestamp}.wav"
        filepath = self.output_dir / filename
        
        print(f"Recording {filename}...")
        
        self.sampling = True
        self.sample_buffer.clear()
        
        sample_thread = threading.Thread(target=self.fast_sample_thread)
        sample_thread.daemon = True
        sample_thread.start()
        
        start_time = time.time()
        target_samples = SAMPLE_RATE * RECORD_DURATION
        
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
                break
                
            time.sleep(0.01)
        self.sampling = False
        if len(collected_samples) < target_samples:
            print(f"Warning: Only collected {len(collected_samples)} samples, padding to {target_samples}")
            collected_samples.extend([0] * (target_samples - len(collected_samples)))
        elif len(collected_samples) > target_samples:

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

            max_val = np.max(np.abs(audio_data))
            avg_val = np.mean(np.abs(audio_data))
            print(f"Ses seviyesi - Max: {max_val}/32767, Ortalama: {avg_val:.0f}")

            self.process_recording(filepath)
            
        except Exception as e:
            print(f"Error saving file: {e}")
            return None
        
        return filepath
    
    def process_recording(self, wav_filepath):
        """Process the recorded wav file with mel-spectrogram script and prediction"""
        try:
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

                # Prediction işlemini çalıştır
                self.run_prediction()
                    
            else:
                print(f"✗ Error processing {wav_filepath.name}")
                if result1.stderr:
                    print(f"Error: {result1.stderr.strip()}")
                    
        except Exception as e:
            print(f"Error running mel-spectrogram script: {e}")
        
        finally:
            # İşlem tamamlandıktan sonra wav dosyasını sil
            self.delete_recording(wav_filepath)
    
    def set_gpio_output(self, active):
        """Set GPIO pin state"""
        if self.gpio_initialized:
            try:
                state = GPIO_ACTIVE_HIGH if active else not GPIO_ACTIVE_HIGH
                GPIO.output(GPIO_PIN, state)
                status = "HIGH" if state else "LOW"
                action = "activated" if active else "deactivated"
                print(f"🔌 GPIO pin {GPIO_PIN} {action} ({status})")
            except Exception as e:
                print(f"❌ Error setting GPIO pin: {e}")
        else:
            print(f"⚠️ GPIO not available, would {'activate' if active else 'deactivate'} pin {GPIO_PIN}")
    
    def delete_recording(self, wav_filepath):
        """Delete the processed wav file to save disk space"""
        try:
            if wav_filepath.exists():
                os.remove(wav_filepath)
                print(f"🗑️ Deleted: {wav_filepath.name}")
            else:
                print(f"⚠️ File not found for deletion: {wav_filepath.name}")
        except Exception as e:
            print(f"❌ Error deleting file {wav_filepath.name}: {e}")
    
    def run_prediction(self):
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
                # Parse prediction results
                self.analyze_predictions(result2.stdout)
                    
            else:
                print("✗ Error during prediction")
                if result2.stderr:
                    print(f"Prediction error: {result2.stderr.strip()}")
                    
        except Exception as e:
            print(f"Error running prediction script: {e}")
    
    def send_water_detection_alert(self, hw_percentage):
        try:
            # API endpoint
            url = "https://www.waguse.com/api.php?action=ekle"
            
            # Headers
            headers = {
                "Content-Type": "application/json"
            }
            
            # Data payload
            data = {
                "username": "admin",
                "password": "admin", 
                "sensor_id": 1,
                "veri_tipi": "su",
                "veri_degeri": "fazla akış",
                "isik_suresi": 0
            }
            
            print(f"🌐 API'ye su tespiti bildirimi gönderiliyor... ({hw_percentage:.1f}% hw)")
            
            response = requests.post(url, headers=headers, json=data, timeout=10)
            
            if response.status_code == 200:
                print("✅ API bildirimi başarılı!")
                print(f"Yanıt: {response.text}")
                return True
            else:
                print(f"❌ API hatası! Status kodu: {response.status_code}")
                print(f"Yanıt: {response.text}")
                return False
                
        except requests.exceptions.Timeout:
            print("API isteği zaman aşımına uğradı")
            return False
        except requests.exceptions.ConnectionError:
            print("İnternet bağlantısı hatası")
            return False
        except requests.exceptions.RequestException as e:
            print(f"API isteği gönderilirken hata: {e}")
            return False
        except Exception as e:
            print(f"Beklenmeyen hata: {e}")
            return False
    
    def analyze_predictions(self, prediction_output):
        try:
            lines = prediction_output.strip().split('\n')
            hw_count = 0
            total_predictions = 0
            
            for line in lines:
                line = line.strip()
                if line and not line.startswith('Processing') and not line.startswith('Loading'):
                    if 'hw' in line.lower():
                        hw_count += 1
                    total_predictions += 1
            
            if total_predictions > 0:
                hw_percentage = (hw_count / total_predictions) * 100
                print(f"Prediction results: {hw_count}/{total_predictions} segments = {hw_percentage:.1f}% hw")
                
                if hw_percentage >= 60:
                    # Su tespit edildi
                    self.consecutive_water_detections += 1
                    print(f"💧 SU ALGILANDI! (Water detected!) - Ardışık: {self.consecutive_water_detections}/{self.water_detection_threshold}")
                    
                    # 2 defa ardışık su tespiti kontrolü
                    if self.consecutive_water_detections >= self.water_detection_threshold:
                        
                        # GPIO pin'i aktive et
                        self.set_gpio_output(True)
                        
                        # API'ye bildirim gönder
                        api_success = self.send_water_detection_alert(hw_percentage)
                        if api_success:
                            print("✅ Su tespiti API'ye başarıyla bildirildi")
                        else:
                            print("❌ API bildirimi başarısız, ancak su tespit edildi")
                        
                        # GPIO pin'i deaktive et (POST işlemi bittikten sonra)
                        self.set_gpio_output(False)
                        
                        self.consecutive_water_detections = 0
                    else:
                        print(f"ℹ Bir daha su tespit edilirse API'ye bildirilecek ({self.water_detection_threshold - self.consecutive_water_detections} kez daha)")
                        
                else:
                    # Su tespit edilmedi, sayacı sıfırla
                    if self.consecutive_water_detections > 0:
                        print(f"🔄 Su tespit edilmedi, ardışık sayaç sıfırlandı (önceki: {self.consecutive_water_detections})")
                        self.consecutive_water_detections = 0
                    else:
                        print(f"❌ Su algılanmadı ({hw_percentage:.1f}% hw)")
            else:
                print("No predictions found in output")
                if self.consecutive_water_detections > 0:
                    self.consecutive_water_detections = 0
                
        except Exception as e:
            print(f"Error analyzing predictions: {e}")
            print(f"Raw output: {prediction_output}")
            if self.consecutive_water_detections > 0:
                self.consecutive_water_detections = 0
    
    def cleanup(self):
        self.sampling = False
        time.sleep(0.5)  
        self.audio.terminate()
        
        # GPIO cleanup
        if self.gpio_initialized:
            try:
                GPIO.output(GPIO_PIN, not GPIO_ACTIVE_HIGH)  # Ensure pin is inactive
                GPIO.cleanup()
                print("🔌 GPIO cleaned up")
            except Exception as e:
                print(f"Error cleaning up GPIO: {e}")
    
    def run(self):
        try:
            while True:
                try:
                    self.record_audio()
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