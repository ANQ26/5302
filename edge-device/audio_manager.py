import numpy as np
import time
import threading
import logging
import os
from typing import Dict, Optional, Any, List, Tuple
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


try:
    import pyaudio
    HAS_PYAUDIO = True
except ImportError:
    HAS_PYAUDIO = False


class AudioSourceType(Enum):
    REAL = "real"
    SIMULATED = "simulated"
    FILE = "file"


@dataclass
class AudioChunk:
    data: np.ndarray
    timestamp: float
    sample_rate: int
    channels: int
    rms_level: Optional[float] = None
    db_level: Optional[float] = None


class MultiChannelAudioCapture:
    def __init__(self,
                 sample_rate: int = 16000,
                 channels: int = 1,
                 chunk_size: int = 1024,
                 device_index: Optional[int] = None,
                 simulate_mode: bool = False,
                 simulate_noise_types: List[str] = None,
                 logger: Optional[logging.Logger] = None):
        
        self.logger = logger or logging.getLogger(__name__)
        
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.device_index = device_index
        
        self.simulate_mode = simulate_mode or not HAS_PYAUDIO
        self.simulate_noise_types = simulate_noise_types or [
            'traffic', 'construction', 'horn', 'ambient'
        ]
        
        self.audio = None
        self.stream = None
        self.is_recording = False
        
        self._audio_buffer: List[np.ndarray] = []
        self._buffer_lock = threading.Lock()
        
        self._sim_thread = None
        self._sim_direction = 0.0
        
        self._source_type = (AudioSourceType.SIMULATED 
                            if self.simulate_mode else AudioSourceType.REAL)
        
        if not HAS_PYAUDIO and not simulate_mode:
            self.logger.warning(
                "PyAudio not installed. Falling back to simulated mode. "
                "Install PyAudio: pip install pyaudio"
            )
            self.simulate_mode = True
            self._source_type = AudioSourceType.SIMULATED
        
        self.logger.info(
            f"MultiChannelAudioCapture initialized: "
            f"sample_rate={sample_rate}, "
            f"channels={channels}, "
            f"chunk_size={chunk_size}, "
            f"source_type={self._source_type.value}"
        )
    
    def start(self):
        if self.is_recording:
            self.logger.warning("Audio capture is already running")
            return
        
        if self.simulate_mode:
            self._start_simulated()
        else:
            self._start_real()
        
        self.is_recording = True
        self.logger.info(f"Audio capture started ({self._source_type.value})")
    
    def _start_real(self):
        try:
            self.audio = pyaudio.PyAudio()
            
            device_info = self._get_device_info()
            if device_info:
                self.logger.info(f"Using audio device: {device_info.get('name', 'Unknown')}")
            
            self.stream = self.audio.open(
                format=pyaudio.paFloat32,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size,
                input_device_index=self.device_index,
                stream_callback=self._audio_callback
            )
            
            self.stream.start_stream()
            
        except Exception as e:
            self.logger.error(f"Failed to start real audio capture: {e}")
            self.logger.info("Falling back to simulated mode")
            self.simulate_mode = True
            self._source_type = AudioSourceType.SIMULATED
            self._start_simulated()
    
    def _get_device_info(self) -> Optional[Dict]:
        if not HAS_PYAUDIO:
            return None
        
        try:
            audio = pyaudio.PyAudio()
            
            if self.device_index is not None:
                return audio.get_device_info_by_index(self.device_index)
            
            default = audio.get_default_input_device_info()
            return default
            
        except Exception as e:
            self.logger.warning(f"Failed to get device info: {e}")
            return None
    
    def _start_simulated(self):
        self._sim_thread = threading.Thread(target=self._simulate_audio_loop, daemon=True)
        self._sim_thread.start()
        self.logger.info("Simulated audio capture started")
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        try:
            audio_data = np.frombuffer(in_data, dtype=np.float32)
            
            if self.channels > 1:
                audio_data = audio_data.reshape(-1, self.channels)
            
            with self._buffer_lock:
                self._audio_buffer.append(audio_data)
                if len(self._audio_buffer) > 1000:
                    self._audio_buffer.pop(0)
                    
        except Exception as e:
            self.logger.error(f"Error in audio callback: {e}")
        
        return (in_data, pyaudio.paContinue if self.is_recording else pyaudio.paComplete)
    
    def _simulate_audio_loop(self):
        noise_idx = 0
        
        while self.is_recording:
            noise_type = self.simulate_noise_types[noise_idx % len(self.simulate_noise_types)]
            noise_idx += 1
            
            audio_data = self._generate_simulated_audio(noise_type)
            
            with self._buffer_lock:
                self._audio_buffer.append(audio_data)
                if len(self._audio_buffer) > 1000:
                    self._audio_buffer.pop(0)
            
            time.sleep(self.chunk_size / self.sample_rate)
    
    def _generate_simulated_audio(self, noise_type: str) -> np.ndarray:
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
        
        if np.random.random() < 0.1:
            self._sim_direction = np.random.uniform(0, 360)
        
        return audio_data.astype(np.float32)
    
    def get_audio_chunk(self, duration_seconds: float = 1.0) -> Optional[AudioChunk]:
        required_samples = int(duration_seconds * self.sample_rate)
        required_chunks = max(1, int(required_samples / self.chunk_size))
        
        with self._buffer_lock:
            if len(self._audio_buffer) < required_chunks:
                return None
            
            chunks = self._audio_buffer[-required_chunks:]
            combined = np.concatenate(chunks)
            
            if len(combined) > required_samples:
                combined = combined[:required_samples]
        
        rms = self._calculate_rms(combined)
        db = self._calculate_db(rms)
        
        return AudioChunk(
            data=combined,
            timestamp=time.time(),
            sample_rate=self.sample_rate,
            channels=self.channels,
            rms_level=rms,
            db_level=db
        )
    
    def _calculate_rms(self, audio: np.ndarray) -> float:
        if len(audio) == 0:
            return 0.0
        return float(np.sqrt(np.mean(audio ** 2)))
    
    def _calculate_db(self, rms: float) -> float:
        if rms <= 0:
            return 0.0
        db = 20 * np.log10(rms) + 94
        return float(max(0, min(120, db)))
    
    def get_current_db_level(self) -> float:
        chunk = self.get_audio_chunk(duration_seconds=0.5)
        if chunk and chunk.db_level is not None:
            return chunk.db_level
        return 0.0
    
    def get_buffer_stats(self) -> Dict:
        with self._buffer_lock:
            buffer_size = len(self._audio_buffer)
            total_samples = sum(len(c) for c in self._audio_buffer)
        
        return {
            'buffer_chunks': buffer_size,
            'buffer_samples': total_samples,
            'buffer_duration_seconds': total_samples / self.sample_rate if self.sample_rate > 0 else 0
        }
    
    def stop(self):
        self.is_recording = False
        
        if self.stream:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception as e:
                self.logger.error(f"Error stopping stream: {e}")
        
        if self.audio:
            try:
                self.audio.terminate()
            except Exception as e:
                self.logger.error(f"Error terminating audio: {e}")
        
        if self._sim_thread and self._sim_thread.is_alive():
            self._sim_thread.join(timeout=2)
        
        with self._buffer_lock:
            self._audio_buffer.clear()
        
        self.logger.info("Audio capture stopped")
    
    def is_using_simulated_mode(self) -> bool:
        return self.simulate_mode
    
    def get_source_type(self) -> AudioSourceType:
        return self._source_type
    
    def get_status(self) -> Dict:
        return {
            'is_recording': self.is_recording,
            'source_type': self._source_type.value,
            'sample_rate': self.sample_rate,
            'channels': self.channels,
            'chunk_size': self.chunk_size,
            'buffer_stats': self.get_buffer_stats()
        }


class MicrophoneArrayManager:
    def __init__(self,
                 num_mics: int = 4,
                 spacing_meters: float = 0.1,
                 sample_rate: int = 16000,
                 speed_of_sound: float = 343.0,
                 array_type: str = "circular",
                 logger: Optional[logging.Logger] = None):
        
        self.logger = logger or logging.getLogger(__name__)
        
        self.num_mics = num_mics
        self.spacing_meters = spacing_meters
        self.sample_rate = sample_rate
        self.speed_of_sound = speed_of_sound
        self.array_type = array_type
        
        self.mic_positions = self._calculate_mic_positions()
        
        self.logger.info(
            f"MicrophoneArrayManager initialized: "
            f"num_mics={num_mics}, "
            f"spacing={spacing_meters}m, "
            f"array_type={array_type}"
        )
    
    def _calculate_mic_positions(self) -> np.ndarray:
        positions = np.zeros((self.num_mics, 2))
        
        if self.array_type == "circular":
            radius = self.spacing_meters / (2 * np.sin(np.pi / self.num_mics))
            for i in range(self.num_mics):
                angle = 2 * np.pi * i / self.num_mics
                positions[i, 0] = radius * np.cos(angle)
                positions[i, 1] = radius * np.sin(angle)
                
        elif self.array_type == "linear":
            for i in range(self.num_mics):
                positions[i, 0] = i * self.spacing_meters
                
        elif self.array_type == "square":
            side = int(np.ceil(np.sqrt(self.num_mics)))
            for i in range(self.num_mics):
                row = i // side
                col = i % side
                positions[i, 0] = col * self.spacing_meters
                positions[i, 1] = row * self.spacing_meters
                
        elif self.array_type == "triangular" and self.num_mics >= 3:
            positions[0] = [0, 0]
            positions[1] = [self.spacing_meters, 0]
            positions[2] = [self.spacing_meters / 2, 
                           self.spacing_meters * np.sqrt(3) / 2]
            for i in range(3, self.num_mics):
                positions[i] = [np.random.uniform(0, self.spacing_meters),
                               np.random.uniform(0, self.spacing_meters)]
        
        return positions
    
    def simulate_array_signals(self,
                                source_direction_degrees: float,
                                source_distance: float = 10.0,
                                base_frequency: float = 440.0,
                                duration: float = 1.0,
                                snr_db: float = 20.0) -> List[np.ndarray]:
        theta = np.radians(source_direction_degrees)
        n_samples = int(duration * self.sample_rate)
        t = np.linspace(0, duration, n_samples)
        
        source_signal = np.sin(2 * np.pi * base_frequency * t)
        
        num_harmonics = 5
        for h in range(2, num_harmonics + 1):
            source_signal += (1.0 / h) * np.sin(2 * np.pi * h * base_frequency * t)
        
        source_signal = source_signal / np.max(np.abs(source_signal))
        
        signals = []
        
        for i in range(self.num_mics):
            x, y = self.mic_positions[i]
            
            mic_to_source = source_distance - (x * np.cos(theta) + y * np.sin(theta))
            delay = mic_to_source / self.speed_of_sound
            delay_samples = int(delay * self.sample_rate)
            
            attenuation = 1.0 / (1 + mic_to_source)
            
            signal = attenuation * np.roll(source_signal, delay_samples)
            
            if delay_samples > 0:
                signal[:delay_samples] = 0
            
            signal_power = np.mean(signal ** 2)
            noise_power = signal_power / (10 ** (snr_db / 10))
            noise = np.sqrt(noise_power) * np.random.randn(n_samples)
            
            signal = signal + noise
            
            signals.append(signal.astype(np.float32))
        
        return signals
    
    def get_mic_positions(self) -> np.ndarray:
        return self.mic_positions.copy()
    
    def get_max_delay_samples(self) -> int:
        max_distance = 2 * self.spacing_meters
        return int((max_distance * self.sample_rate) / self.speed_of_sound) + 1
    
    def get_status(self) -> Dict:
        return {
            'num_mics': self.num_mics,
            'spacing_meters': self.spacing_meters,
            'sample_rate': self.sample_rate,
            'speed_of_sound': self.speed_of_sound,
            'array_type': self.array_type,
            'max_delay_samples': self.get_max_delay_samples()
        }


def create_audio_capture(config_dict: Dict = None, logger: logging.Logger = None) -> MultiChannelAudioCapture:
    config_dict = config_dict or {}
    audio_config = config_dict.get('audio', {})
    simulation_config = config_dict.get('simulation', {})
    
    return MultiChannelAudioCapture(
        sample_rate=audio_config.get('sample_rate', 16000),
        channels=audio_config.get('channels', 1),
        chunk_size=audio_config.get('chunk_size', 1024),
        device_index=audio_config.get('device_index'),
        simulate_mode=simulation_config.get('enabled', False),
        simulate_noise_types=simulation_config.get('noise_types', 
            ['traffic', 'construction', 'horn', 'ambient']),
        logger=logger
    )


def create_mic_array(config_dict: Dict = None, logger: logging.Logger = None) -> MicrophoneArrayManager:
    config_dict = config_dict or {}
    mic_config = config_dict.get('microphone_array', {})
    audio_config = config_dict.get('audio', {})
    
    array_type_str = mic_config.get('array_type', 'circular')
    
    return MicrophoneArrayManager(
        num_mics=mic_config.get('num_mics', 4),
        spacing_meters=mic_config.get('spacing_meters', 0.1),
        sample_rate=audio_config.get('sample_rate', 16000),
        speed_of_sound=mic_config.get('speed_of_sound', 343.0),
        array_type=array_type_str,
        logger=logger
    )


if __name__ == "__main__":
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("Testing MultiChannelAudioCapture")
    print("=" * 50)
    
    capture = MultiChannelAudioCapture(
        sample_rate=16000,
        channels=1,
        simulate_mode=True
    )
    
    print(f"Status: {capture.get_status()}")
    
    print("\nStarting capture...")
    capture.start()
    
    print("\nWaiting for audio buffer...")
    time.sleep(2)
    
    chunk = capture.get_audio_chunk(duration_seconds=1.0)
    if chunk:
        print(f"Captured audio: {len(chunk.data)} samples")
        print(f"RMS: {chunk.rms_level:.4f}")
        print(f"DB Level: {chunk.db_level:.1f} dB")
    else:
        print("No audio data available yet")
    
    print(f"\nBuffer stats: {capture.get_buffer_stats()}")
    
    print("\n\nTesting MicrophoneArrayManager")
    print("=" * 50)
    
    mic_array = MicrophoneArrayManager(
        num_mics=4,
        spacing_meters=0.1,
        array_type="circular"
    )
    
    print(f"Mic positions:\n{mic_array.get_mic_positions()}")
    print(f"Max delay samples: {mic_array.get_max_delay_samples()}")
    
    print("\nSimulating array signals...")
    test_direction = 45.0
    signals = mic_array.simulate_array_signals(
        source_direction_degrees=test_direction,
        duration=0.5,
        snr_db=25.0
    )
    
    print(f"Generated {len(signals)} signals, each {len(signals[0])} samples")
    
    print("\nStopping capture...")
    capture.stop()
    
    print("Done.")
