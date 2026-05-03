import numpy as np
import logging
from typing import Optional, Dict, Tuple, List
from dataclasses import dataclass
from enum import Enum


try:
    from scipy import signal
    from scipy.signal import butter, lfilter, filtfilt, stft, istft
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


class NoiseReductionMethod(Enum):
    SPECTRAL_GATING = "spectral_gating"
    SPECTRAL_SUBTRACTION = "spectral_subtraction"
    WIENER_FILTER = "wiener"


class FilterType(Enum):
    BUTTERWORTH = "butterworth"
    FIR = "fir"


@dataclass
class PreprocessingConfig:
    noise_reduction_enabled: bool = True
    noise_reduction_method: NoiseReductionMethod = NoiseReductionMethod.SPECTRAL_GATING
    noise_floor_frames: int = 10
    
    filtering_enabled: bool = True
    highpass_hz: float = 20.0
    lowpass_hz: float = 8000.0
    filter_order: int = 5
    filter_type: FilterType = FilterType.BUTTERWORTH
    
    normalization_enabled: bool = True
    target_rms: float = 0.1
    
    dc_removal_enabled: bool = True
    gain_control_enabled: bool = False
    target_peak: float = 0.9


class AudioPreprocessor:
    def __init__(self,
                 sample_rate: int = 16000,
                 config: Optional[PreprocessingConfig] = None,
                 logger: Optional[logging.Logger] = None):
        
        self.sample_rate = sample_rate
        self.config = config or PreprocessingConfig()
        self.logger = logger or logging.getLogger(__name__)
        
        self._noise_floor: Optional[np.ndarray] = None
        self._noise_frame_count: int = 0
        self._filter_coefficients: Optional[Tuple] = None
        
        self._initialize_filters()
        
        self.logger.info(
            f"AudioPreprocessor initialized: "
            f"sample_rate={sample_rate}, "
            f"noise_reduction={'enabled' if self.config.noise_reduction_enabled else 'disabled'}, "
            f"filtering={'enabled' if self.config.filtering_enabled else 'disabled'}"
        )
    
    def _initialize_filters(self):
        if not SCIPY_AVAILABLE:
            self.logger.warning("scipy not available, some features will be disabled")
            return
        
        if self.config.filtering_enabled:
            nyquist = 0.5 * self.sample_rate
            
            low = self.config.highpass_hz / nyquist
            high = self.config.lowpass_hz / nyquist
            
            if self.config.filter_type == FilterType.BUTTERWORTH:
                b, a = butter(
                    self.config.filter_order,
                    [low, high],
                    btype='band',
                    analog=False
                )
                self._filter_coefficients = (b, a)
                self.logger.debug(f"Butterworth filter initialized: {self.config.highpass_hz}-{self.config.lowpass_hz} Hz")
    
    def process(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) == 0:
            return audio
        
        audio = audio.astype(np.float32)
        
        if self.config.dc_removal_enabled:
            audio = self._remove_dc(audio)
        
        if self.config.filtering_enabled and self._filter_coefficients is not None:
            audio = self._apply_filter(audio)
        
        if self.config.noise_reduction_enabled:
            audio = self._reduce_noise(audio)
        
        if self.config.normalization_enabled:
            audio = self._normalize(audio)
        
        if self.config.gain_control_enabled:
            audio = self._apply_gain_control(audio)
        
        return audio
    
    def _remove_dc(self, audio: np.ndarray) -> np.ndarray:
        return audio - np.mean(audio)
    
    def _apply_filter(self, audio: np.ndarray) -> np.ndarray:
        if not SCIPY_AVAILABLE or self._filter_coefficients is None:
            return audio
        
        try:
            b, a = self._filter_coefficients
            return filtfilt(b, a, audio)
        except Exception as e:
            self.logger.error(f"Filter application error: {e}")
            return audio
    
    def estimate_noise_floor(self, audio: np.ndarray) -> np.ndarray:
        if not SCIPY_AVAILABLE:
            return np.zeros(1)
        
        try:
            f, t, Zxx = stft(
                audio,
                fs=self.sample_rate,
                nperseg=512,
                noverlap=256
            )
            
            magnitude = np.abs(Zxx)
            noise_estimate = np.percentile(magnitude, 10, axis=1)
            
            if self._noise_floor is None:
                self._noise_floor = noise_estimate
            else:
                alpha = 0.1
                self._noise_floor = (1 - alpha) * self._noise_floor + alpha * noise_estimate
            
            self._noise_frame_count += 1
            
            return self._noise_floor
            
        except Exception as e:
            self.logger.error(f"Noise floor estimation error: {e}")
            return np.zeros(1)
    
    def _reduce_noise(self, audio: np.ndarray) -> np.ndarray:
        if not SCIPY_AVAILABLE:
            return audio
        
        try:
            if self._noise_floor is None:
                self.estimate_noise_floor(audio)
                return audio
            
            f, t, Zxx = stft(
                audio,
                fs=self.sample_rate,
                nperseg=512,
                noverlap=256
            )
            
            magnitude = np.abs(Zxx)
            phase = np.angle(Zxx)
            
            if self.config.noise_reduction_method == NoiseReductionMethod.SPECTRAL_GATING:
                threshold = 1.5 * self._noise_floor[:, np.newaxis]
                mask = magnitude > threshold
                magnitude_clean = magnitude * mask.astype(float)
                
            elif self.config.noise_reduction_method == NoiseReductionMethod.SPECTRAL_SUBTRACTION:
                noise_expanded = self._noise_floor[:, np.newaxis]
                alpha = 2.0
                beta = 0.01
                magnitude_clean = np.maximum(
                    magnitude ** alpha - noise_expanded ** alpha,
                    beta * noise_expanded ** alpha
                )
                magnitude_clean = magnitude_clean ** (1 / alpha)
                
            elif self.config.noise_reduction_method == NoiseReductionMethod.WIENER_FILTER:
                noise_power = self._noise_floor[:, np.newaxis] ** 2
                signal_power = magnitude ** 2
                wiener_gain = signal_power / (signal_power + noise_power + 1e-10)
                magnitude_clean = magnitude * wiener_gain
                
            else:
                magnitude_clean = magnitude
            
            Zxx_clean = magnitude_clean * np.exp(1j * phase)
            
            _, audio_clean = istft(
                Zxx_clean,
                fs=self.sample_rate,
                nperseg=512,
                noverlap=256
            )
            
            if len(audio_clean) > len(audio):
                audio_clean = audio_clean[:len(audio)]
            elif len(audio_clean) < len(audio):
                audio_clean = np.pad(audio_clean, (0, len(audio) - len(audio_clean)))
            
            return audio_clean.astype(np.float32)
            
        except Exception as e:
            self.logger.error(f"Noise reduction error: {e}")
            return audio
    
    def _normalize(self, audio: np.ndarray) -> np.ndarray:
        rms = np.sqrt(np.mean(audio ** 2))
        
        if rms < 1e-10:
            return audio
        
        gain = self.config.target_rms / rms
        return audio * gain
    
    def _apply_gain_control(self, audio: np.ndarray) -> np.ndarray:
        peak = np.max(np.abs(audio))
        
        if peak < 1e-10:
            return audio
        
        gain = self.config.target_peak / peak
        return audio * gain
    
    def apply_pre_emphasis(self, audio: np.ndarray, alpha: float = 0.97) -> np.ndarray:
        if len(audio) < 2:
            return audio
        
        return np.append(audio[0], audio[1:] - alpha * audio[:-1])
    
    def apply_de_emphasis(self, audio: np.ndarray, alpha: float = 0.97) -> np.ndarray:
        if len(audio) < 2:
            return audio
        
        de_emphasized = np.zeros_like(audio)
        de_emphasized[0] = audio[0]
        for i in range(1, len(audio)):
            de_emphasized[i] = audio[i] + alpha * de_emphasized[i - 1]
        
        return de_emphasized
    
    def calculate_rms(self, audio: np.ndarray) -> float:
        return float(np.sqrt(np.mean(audio ** 2)))
    
    def calculate_peak(self, audio: np.ndarray) -> float:
        return float(np.max(np.abs(audio)))
    
    def calculate_snr_estimate(self, audio: np.ndarray) -> Optional[float]:
        if self._noise_floor is None or not SCIPY_AVAILABLE:
            return None
        
        try:
            f, t, Zxx = stft(
                audio,
                fs=self.sample_rate,
                nperseg=512,
                noverlap=256
            )
            
            signal_power = np.sum(np.abs(Zxx) ** 2)
            noise_power = np.sum(self._noise_floor ** 2) * Zxx.shape[1]
            
            if noise_power < 1e-10:
                return None
            
            snr = 10 * np.log10(signal_power / noise_power)
            return float(snr)
            
        except Exception as e:
            self.logger.error(f"SNR estimation error: {e}")
            return None
    
    def get_audio_stats(self, audio: np.ndarray) -> Dict:
        stats = {
            'rms': self.calculate_rms(audio),
            'peak': self.calculate_peak(audio),
            'min': float(np.min(audio)),
            'max': float(np.max(audio)),
            'mean': float(np.mean(audio)),
            'std': float(np.std(audio)),
            'duration': len(audio) / self.sample_rate,
            'samples': len(audio)
        }
        
        snr = self.calculate_snr_estimate(audio)
        if snr is not None:
            stats['snr_estimate_db'] = snr
        
        if self._noise_floor is not None:
            stats['noise_floor_estimated'] = True
        
        return stats
    
    def reset_noise_floor(self):
        self._noise_floor = None
        self._noise_frame_count = 0
        self.logger.info("Noise floor reset")


def create_preprocessor(config_dict: Dict, sample_rate: int = 16000, 
                         logger: logging.Logger = None) -> AudioPreprocessor:
    preproc_config = PreprocessingConfig()
    
    if 'noise_reduction' in config_dict:
        nr_config = config_dict['noise_reduction']
        preproc_config.noise_reduction_enabled = nr_config.get('enabled', True)
        method_str = nr_config.get('method', 'spectral_gating')
        if method_str == 'spectral_gating':
            preproc_config.noise_reduction_method = NoiseReductionMethod.SPECTRAL_GATING
        elif method_str == 'spectral_subtraction':
            preproc_config.noise_reduction_method = NoiseReductionMethod.SPECTRAL_SUBTRACTION
        elif method_str == 'wiener':
            preproc_config.noise_reduction_method = NoiseReductionMethod.WIENER_FILTER
        preproc_config.noise_floor_frames = nr_config.get('noise_floor_estimation_frames', 10)
    
    if 'filtering' in config_dict:
        filt_config = config_dict['filtering']
        preproc_config.filtering_enabled = filt_config.get('enabled', True)
        preproc_config.highpass_hz = filt_config.get('highpass_hz', 20.0)
        preproc_config.lowpass_hz = filt_config.get('lowpass_hz', 8000.0)
    
    if 'normalization' in config_dict:
        norm_config = config_dict['normalization']
        preproc_config.normalization_enabled = norm_config.get('enabled', True)
        preproc_config.target_rms = norm_config.get('target_rms', 0.1)
    
    return AudioPreprocessor(
        sample_rate=sample_rate,
        config=preproc_config,
        logger=logger
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("Testing Audio Preprocessor")
    print("=" * 50)
    
    preprocessor = AudioPreprocessor(sample_rate=16000)
    
    test_audio = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000))
    test_audio = test_audio.astype(np.float32)
    test_audio += 0.1 * np.random.randn(16000).astype(np.float32)
    
    print(f"\nOriginal audio stats: {preprocessor.get_audio_stats(test_audio)}")
    
    preprocessor.estimate_noise_floor(test_audio[:8000])
    
    processed = preprocessor.process(test_audio)
    
    print(f"Processed audio stats: {preprocessor.get_audio_stats(processed)}")
    
    print(f"\nProcessing complete.")
    print(f"Original RMS: {preprocessor.calculate_rms(test_audio):.4f}")
    print(f"Processed RMS: {preprocessor.calculate_rms(processed):.4f}")
