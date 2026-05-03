import numpy as np
import logging
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass
from enum import Enum


class ArrayType(Enum):
    LINEAR = "linear"
    CIRCULAR = "circular"
    TRIANGULAR = "triangular"
    SQUARE = "square"


@dataclass
class TDOAResult:
    delays: np.ndarray
    direction_degrees: float
    confidence: float
    method: str
    raw_correlations: Optional[np.ndarray] = None


class EnhancedTDOALocalizer:
    def __init__(self,
                 num_mics: int = 4,
                 spacing_meters: float = 0.1,
                 sample_rate: int = 16000,
                 speed_of_sound: float = 343.0,
                 array_type: ArrayType = ArrayType.CIRCULAR,
                 max_delay_samples: int = 50,
                 logger: Optional[logging.Logger] = None):
        
        self.num_mics = num_mics
        self.spacing_meters = spacing_meters
        self.sample_rate = sample_rate
        self.speed_of_sound = speed_of_sound
        self.array_type = array_type
        self.max_delay_samples = max_delay_samples
        self.logger = logger or logging.getLogger(__name__)
        
        self.mic_positions = self._calculate_mic_positions()
        self.max_physical_delay = int(
            (2 * spacing_meters * sample_rate) / speed_of_sound
        ) + 1
        
        self.logger.info(
            f"TDOA Localizer initialized: {num_mics} mics, "
            f"{array_type.value} array, spacing: {spacing_meters}m, "
            f"max delay: {self.max_physical_delay} samples"
        )
    
    def _calculate_mic_positions(self) -> np.ndarray:
        positions = np.zeros((self.num_mics, 2))
        
        if self.array_type == ArrayType.CIRCULAR:
            radius = self.spacing_meters / (2 * np.sin(np.pi / self.num_mics))
            for i in range(self.num_mics):
                angle = 2 * np.pi * i / self.num_mics
                positions[i, 0] = radius * np.cos(angle)
                positions[i, 1] = radius * np.sin(angle)
                
        elif self.array_type == ArrayType.LINEAR:
            for i in range(self.num_mics):
                positions[i, 0] = i * self.spacing_meters
                
        elif self.array_type == ArrayType.SQUARE:
            side = int(np.ceil(np.sqrt(self.num_mics)))
            for i in range(self.num_mics):
                row = i // side
                col = i % side
                positions[i, 0] = col * self.spacing_meters
                positions[i, 1] = row * self.spacing_meters
                
        elif self.array_type == ArrayType.TRIANGULAR:
            positions[0] = [0, 0]
            positions[1] = [self.spacing_meters, 0]
            positions[2] = [self.spacing_meters / 2, 
                           self.spacing_meters * np.sqrt(3) / 2]
            for i in range(3, self.num_mics):
                positions[i] = [np.random.uniform(0, self.spacing_meters),
                               np.random.uniform(0, self.spacing_meters)]
        
        return positions
    
    def gcc_phat(self, signal1: np.ndarray, signal2: np.ndarray,
                  max_delay: Optional[int] = None) -> Tuple[float, float, np.ndarray]:
        if max_delay is None:
            max_delay = self.max_physical_delay
        
        n = len(signal1) + len(signal2) - 1
        n = 1 << (n - 1).bit_length()
        
        f1 = np.fft.fft(signal1, n)
        f2 = np.fft.fft(signal2, n)
        
        R = f1 * np.conj(f2)
        R_abs = np.abs(R)
        R_abs[R_abs < 1e-10] = 1e-10
        
        R_phat = R / R_abs
        
        r = np.fft.ifft(R_phat)
        
        r = np.concatenate([r[-max_delay:], r[:max_delay + 1]])
        
        peak_idx = np.argmax(np.abs(r))
        delay = peak_idx - max_delay
        
        peak_value = np.abs(r[peak_idx])
        
        return float(delay), float(peak_value), r
    
    def gcc_phat_weighted(self, signal1: np.ndarray, signal2: np.ndarray,
                           max_delay: Optional[int] = None,
                           weighting: str = 'phat') -> Tuple[float, float, np.ndarray]:
        if max_delay is None:
            max_delay = self.max_physical_delay
        
        n = len(signal1) + len(signal2) - 1
        n = 1 << (n - 1).bit_length()
        
        f1 = np.fft.fft(signal1, n)
        f2 = np.fft.fft(signal2, n)
        
        R = f1 * np.conj(f2)
        R_abs = np.abs(R)
        R_abs[R_abs < 1e-10] = 1e-10
        
        if weighting == 'phat':
            R_weighted = R / R_abs
        elif weighting == 'roth':
            P1 = np.abs(f1) ** 2
            P1[P1 < 1e-10] = 1e-10
            R_weighted = R / P1
        elif weighting == 'scot':
            P1 = np.abs(f1) ** 2
            P2 = np.abs(f2) ** 2
            denom = np.sqrt(P1 * P2)
            denom[denom < 1e-10] = 1e-10
            R_weighted = R / denom
        elif weighting == 'ml':
            P1 = np.abs(f1) ** 2
            P2 = np.abs(f2) ** 2
            coherence = np.abs(R) ** 2 / (P1 * P2 + 1e-10)
            coherence = np.clip(coherence, 0, 0.99)
            weight = coherence / (1 - coherence + 1e-10)
            R_weighted = R * weight
        else:
            R_weighted = R
        
        r = np.fft.ifft(R_weighted)
        
        r = np.concatenate([r[-max_delay:], r[:max_delay + 1]])
        
        peak_idx = np.argmax(np.abs(r))
        delay = peak_idx - max_delay
        
        peak_value = np.abs(r[peak_idx])
        
        return float(delay), float(peak_value), r
    
    def multi_band_gcc(self, signal1: np.ndarray, signal2: np.ndarray,
                        max_delay: Optional[int] = None,
                        num_bands: int = 4) -> float:
        if max_delay is None:
            max_delay = self.max_physical_delay
        
        n = len(signal1)
        band_size = n // num_bands
        
        delays = []
        weights = []
        
        for i in range(num_bands):
            start = i * band_size
            end = start + band_size if i < num_bands - 1 else n
            
            s1_band = signal1[start:end]
            s2_band = signal2[start:end]
            
            if len(s1_band) < 100:
                continue
                
            delay, peak, _ = self.gcc_phat(s1_band, s2_band, max_delay)
            delays.append(delay)
            weights.append(peak)
        
        if not delays:
            return 0.0
        
        weights = np.array(weights)
        weights = weights / (weights.sum() + 1e-10)
        
        weighted_delay = np.sum(np.array(delays) * weights)
        return float(weighted_delay)
    
    def estimate_delays(self, audio_signals: List[np.ndarray],
                        method: str = 'phat') -> Optional[np.ndarray]:
        if len(audio_signals) != self.num_mics:
            self.logger.warning(
                f"Expected {self.num_mics} signals, got {len(audio_signals)}"
            )
            return None
        
        delays = np.zeros(self.num_mics)
        reference = audio_signals[0]
        
        for i in range(1, self.num_mics):
            if method == 'phat':
                delay, _, _ = self.gcc_phat(reference, audio_signals[i])
            elif method == 'weighted':
                delay, _, _ = self.gcc_phat_weighted(reference, audio_signals[i], weighting='phat')
            elif method == 'multiband':
                delay = self.multi_band_gcc(reference, audio_signals[i])
            else:
                delay, _, _ = self.gcc_phat(reference, audio_signals[i])
            
            delays[i] = delay
        
        return delays
    
    def estimate_direction_music(self, audio_signals: List[np.ndarray],
                                  num_sources: int = 1) -> List[float]:
        if len(audio_signals) < 2:
            return [0.0]
        
        n = len(audio_signals[0])
        X = np.array(audio_signals)
        
        R = np.dot(X, X.conj().T) / n
        
        eigvals, eigvecs = np.linalg.eigh(R)
        
        noise_subspace = eigvecs[:, :-num_sources]
        
        angles = np.linspace(0, 360, 360)
        spectrum = []
        
        for angle in angles:
            theta = np.radians(angle)
            
            a = np.exp(
                -2j * np.pi * self.sample_rate / self.speed_of_sound *
                (self.mic_positions[:, 0] * np.cos(theta) + 
                 self.mic_positions[:, 1] * np.sin(theta))
            )
            
            a = a.reshape(-1, 1)
            denom = np.abs(np.dot(a.conj().T, np.dot(noise_subspace, np.dot(noise_subspace.conj().T, a))))
            spectrum.append(1.0 / (denom[0, 0].real + 1e-10))
        
        spectrum = np.array(spectrum)
        spectrum = spectrum / spectrum.max()
        
        peaks = self._find_peaks(spectrum, num_peaks=num_sources)
        
        return [float(angles[p]) for p in peaks]
    
    def _find_peaks(self, data: np.ndarray, num_peaks: int = 1) -> List[int]:
        peaks = []
        data = data.copy()
        
        for _ in range(num_peaks):
            peak_idx = np.argmax(data)
            peaks.append(peak_idx)
            
            start = max(0, peak_idx - 10)
            end = min(len(data), peak_idx + 11)
            data[start:end] = 0
        
        return peaks
    
    def estimate_direction_tdoa(self, delays: np.ndarray) -> Tuple[float, float]:
        if delays is None:
            return 0.0, 0.0
        
        thetas = np.linspace(0, 2 * np.pi, 360)
        best_theta = 0
        best_score = -np.inf
        all_scores = []
        
        for theta in thetas:
            score = 0
            
            for i in range(1, self.num_mics):
                dx = self.mic_positions[i, 0] - self.mic_positions[0, 0]
                dy = self.mic_positions[i, 1] - self.mic_positions[0, 1]
                
                expected_delay = -(dx * np.cos(theta) + dy * np.sin(theta)) / self.speed_of_sound
                expected_delay_samples = expected_delay * self.sample_rate
                
                score += -np.abs(delays[i] - expected_delay_samples)
            
            all_scores.append(score)
            if score > best_score:
                best_score = score
                best_theta = theta
        
        all_scores = np.array(all_scores)
        score_range = all_scores.max() - all_scores.min()
        
        if score_range > 0:
            confidence = float(1.0 - (all_scores.max() - best_score) / (score_range + 1e-10))
        else:
            confidence = 0.5
        
        return float(np.degrees(best_theta)), confidence
    
    def localize(self, audio_signals: List[np.ndarray],
                 method: str = 'tdoa') -> TDOAResult:
        if method == 'music' and len(audio_signals) >= 3:
            directions = self.estimate_direction_music(audio_signals)
            return TDOAResult(
                delays=np.zeros(len(audio_signals)),
                direction_degrees=directions[0] if directions else 0.0,
                confidence=0.7,
                method='music'
            )
        
        delays = self.estimate_delays(audio_signals, method='phat')
        
        if delays is None:
            return TDOAResult(
                delays=np.zeros(self.num_mics),
                direction_degrees=0.0,
                confidence=0.0,
                method='failed'
            )
        
        direction, confidence = self.estimate_direction_tdoa(delays)
        
        return TDOAResult(
            delays=delays,
            direction_degrees=direction,
            confidence=confidence,
            method='tdoa-gcc-phat'
        )
    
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
    
    def validate_localization(self, 
                                actual_direction_degrees: float,
                                audio_signals: List[np.ndarray]) -> Dict:
        result = self.localize(audio_signals)
        
        error = np.abs(result.direction_degrees - actual_direction_degrees)
        if error > 180:
            error = 360 - error
        
        return {
            'actual_direction': actual_direction_degrees,
            'estimated_direction': result.direction_degrees,
            'error_degrees': error,
            'confidence': result.confidence,
            'delays': result.delays.tolist() if result.delays is not None else [],
            'method': result.method
        }


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    
    print("Testing Enhanced TDOA Localizer")
    print("=" * 60)
    
    localizer = EnhancedTDOALocalizer(
        num_mics=4,
        spacing_meters=0.1,
        sample_rate=16000,
        array_type=ArrayType.CIRCULAR
    )
    
    test_directions = [0, 45, 90, 135, 180, 225, 270, 315]
    
    print(f"\n{'Direction':>12} | {'Estimated':>12} | {'Error':>10} | {'Confidence':>10}")
    print("-" * 60)
    
    total_error = 0
    for actual_dir in test_directions:
        signals = localizer.simulate_array_signals(
            source_direction_degrees=actual_dir,
            source_distance=15.0,
            base_frequency=800.0,
            duration=0.5,
            snr_db=25.0
        )
        
        result = localizer.localize(signals)
        
        error = np.abs(result.direction_degrees - actual_dir)
        if error > 180:
            error = 360 - error
        
        total_error += error
        
        print(f"{actual_dir:>10}° | {result.direction_degrees:>10.1f}° | "
              f"{error:>8.1f}° | {result.confidence:>8.2f}")
    
    avg_error = total_error / len(test_directions)
    print("-" * 60)
    print(f"\nAverage localization error: {avg_error:.2f} degrees")
    
    print("\n\nTesting multi-channel GCC-PHAT...")
    signals = localizer.simulate_array_signals(
        source_direction_degrees=60.0,
        duration=1.0,
        snr_db=20.0
    )
    
    delays = localizer.estimate_delays(signals, method='phat')
    print(f"Estimated delays (samples): {delays}")
    
    direction, confidence = localizer.estimate_direction_tdoa(delays)
    print(f"Estimated direction: {direction:.1f}° (confidence: {confidence:.2f})")
