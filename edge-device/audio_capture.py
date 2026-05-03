import numpy as np
import time
import threading
try:
    import pyaudio
    HAS_PYAUDIO = True
except ImportError:
    HAS_PYAUDIO = False
    print("PyAudio not installed. Using simulated audio data.")


class AudioCapture:
    def __init__(self, sample_rate=16000, channels=1, chunk_size=1024):
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.audio = None
        self.stream = None
        self.is_recording = False
        self.audio_buffer = []
        self.lock = threading.Lock()
        
    def start(self):
        if HAS_PYAUDIO:
            try:
                self.audio = pyaudio.PyAudio()
                self.stream = self.audio.open(
                    format=pyaudio.paFloat32,
                    channels=self.channels,
                    rate=self.sample_rate,
                    input=True,
                    frames_per_buffer=self.chunk_size,
                    stream_callback=self._audio_callback
                )
                self.is_recording = True
                print(f"Audio capture started. Sample rate: {self.sample_rate}Hz")
            except Exception as e:
                print(f"Failed to start audio capture: {e}")
                print("Using simulated audio mode.")
                self._start_simulated()
        else:
            self._start_simulated()
            
    def _start_simulated(self):
        self.is_recording = True
        self.sim_thread = threading.Thread(target=self._simulate_audio, daemon=True)
        self.sim_thread.start()
        print("Simulated audio capture started.")
        
    def _audio_callback(self, in_data, frame_count, time_info, status):
        audio_data = np.frombuffer(in_data, dtype=np.float32)
        with self.lock:
            self.audio_buffer.append(audio_data)
            if len(self.audio_buffer) > 100:
                self.audio_buffer.pop(0)
        return (in_data, pyaudio.paContinue)
    
    def _simulate_audio(self):
        noise_types = ['traffic', 'construction', 'horn', 'ambient']
        current_idx = 0
        
        while self.is_recording:
            noise_type = noise_types[current_idx % len(noise_types)]
            current_idx += 1
            
            if noise_type == 'traffic':
                freq = np.random.uniform(100, 500)
                amplitude = np.random.uniform(0.3, 0.6)
            elif noise_type == 'construction':
                freq = np.random.uniform(50, 300)
                amplitude = np.random.uniform(0.5, 0.8)
            elif noise_type == 'horn':
                freq = np.random.uniform(800, 2000)
                amplitude = np.random.uniform(0.6, 0.9)
            else:
                freq = np.random.uniform(50, 200)
                amplitude = np.random.uniform(0.1, 0.3)
                
            t = np.linspace(0, self.chunk_size / self.sample_rate, self.chunk_size)
            audio_data = amplitude * np.sin(2 * np.pi * freq * t)
            audio_data += 0.1 * np.random.randn(self.chunk_size)
            
            with self.lock:
                self.audio_buffer.append(audio_data.astype(np.float32))
                if len(self.audio_buffer) > 100:
                    self.audio_buffer.pop(0)
                    
            time.sleep(self.chunk_size / self.sample_rate)
            
    def get_audio_chunk(self, duration_seconds=1.0):
        required_chunks = int(duration_seconds * self.sample_rate / self.chunk_size)
        
        with self.lock:
            if len(self.audio_buffer) < required_chunks:
                return None
                
            chunks = self.audio_buffer[-required_chunks:]
            combined = np.concatenate(chunks)
            
        return combined
    
    def get_rms_level(self, audio_data=None):
        if audio_data is None:
            audio_data = self.get_audio_chunk(duration_seconds=0.5)
            
        if audio_data is None:
            return 0
            
        rms = np.sqrt(np.mean(audio_data ** 2))
        
        if rms <= 0:
            return 0
            
        db = 20 * np.log10(rms) + 94
        
        return max(0, min(120, db))
    
    def stop(self):
        self.is_recording = False
        
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            
        if self.audio:
            self.audio.terminate()
            
        print("Audio capture stopped.")


class MicrophoneArray:
    def __init__(self, num_mics=4, spacing_meters=0.1, sample_rate=16000):
        self.num_mics = num_mics
        self.spacing_meters = spacing_meters
        self.sample_rate = sample_rate
        self.speed_of_sound = 343.0
        
        self.mic_positions = self._calculate_mic_positions()
        
    def _calculate_mic_positions(self):
        positions = []
        for i in range(self.num_mics):
            angle = 2 * np.pi * i / self.num_mics
            x = self.spacing_meters * np.cos(angle)
            y = self.spacing_meters * np.sin(angle)
            positions.append((x, y))
        return positions
    
    def calculate_tdoa(self, audio_signals):
        if len(audio_signals) != self.num_mics:
            return None
            
        delays = np.zeros(self.num_mics)
        reference = audio_signals[0]
        
        for i in range(1, self.num_mics):
            delay = self._gcc_phat(reference, audio_signals[i])
            delays[i] = delay
            
        return delays
    
    def _gcc_phat(self, signal1, signal2):
        n = len(signal1) + len(signal2) - 1
        n = 1 << (n - 1).bit_length()
        
        f1 = np.fft.fft(signal1, n)
        f2 = np.fft.fft(signal2, n)
        
        R = f1 * np.conj(f2)
        R = R / (np.abs(R) + 1e-10)
        
        r = np.fft.ifft(R)
        
        max_idx = np.argmax(np.abs(r))
        if max_idx > n // 2:
            max_idx -= n
            
        delay_samples = max_idx
        return delay_samples
    
    def estimate_direction(self, delays):
        if delays is None:
            return None
            
        thetas = np.linspace(0, 2 * np.pi, 360)
        best_theta = 0
        best_score = -np.inf
        
        for theta in thetas:
            score = 0
            
            for i in range(1, self.num_mics):
                dx = self.mic_positions[i][0] - self.mic_positions[0][0]
                dy = self.mic_positions[i][1] - self.mic_positions[0][1]
                
                expected_delay = -(dx * np.cos(theta) + dy * np.sin(theta)) / self.speed_of_sound
                expected_delay_samples = expected_delay * self.sample_rate
                
                score += -np.abs(delays[i] - expected_delay_samples)
                
            if score > best_score:
                best_score = score
                best_theta = theta
                
        return np.degrees(best_theta)
    
    def simulate_array_audio(self, source_direction_degrees, source_distance=10.0, 
                              base_frequency=440, duration=1.0):
        theta = np.radians(source_direction_degrees)
        t = np.linspace(0, duration, int(self.sample_rate * duration))
        
        signals = []
        
        for i, (x, y) in enumerate(self.mic_positions):
            mic_to_source = source_distance - (x * np.cos(theta) + y * np.sin(theta))
            delay = mic_to_source / self.speed_of_sound
            delay_samples = int(delay * self.sample_rate)
            
            signal = np.sin(2 * np.pi * base_frequency * t)
            attenuation = 1.0 / (1 + mic_to_source)
            signal = attenuation * signal
            signal += 0.05 * np.random.randn(len(signal))
            
            if delay_samples > 0:
                signal = np.concatenate([np.zeros(delay_samples), signal[:-delay_samples]])
                
            signals.append(signal.astype(np.float32))
            
        return signals


if __name__ == "__main__":
    capture = AudioCapture()
    capture.start()
    
    print("Testing audio capture...")
    time.sleep(2)
    
    audio = capture.get_audio_chunk(duration_seconds=1.0)
    if audio is not None:
        db = capture.get_rms_level(audio)
        print(f"Captured audio length: {len(audio)} samples")
        print(f"Current noise level: {db:.1f} dB")
    else:
        print("No audio data available yet.")
    
    print("\nTesting microphone array TDOA...")
    mic_array = MicrophoneArray(num_mics=4, spacing_meters=0.1)
    
    test_direction = 45
    signals = mic_array.simulate_array_audio(
        source_direction_degrees=test_direction,
        source_distance=20.0,
        base_frequency=800,
        duration=0.5
    )
    
    delays = mic_array.calculate_tdoa(signals)
    estimated_direction = mic_array.estimate_direction(delays)
    
    print(f"Actual direction: {test_direction} degrees")
    print(f"Estimated direction: {estimated_direction:.1f} degrees")
    print(f"Delay estimates (samples): {delays}")
    
    capture.stop()
