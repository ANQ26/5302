import numpy as np
import os
import json
import logging
from typing import Dict, Tuple, Optional, List
from pathlib import Path

try:
    import tflite_runtime.interpreter as tflite
    TFLITE_AVAILABLE = True
except ImportError:
    try:
        import tensorflow as tf
        TFLITE_AVAILABLE = True
        tflite = tf.lite
    except ImportError:
        TFLITE_AVAILABLE = False


class TFLiteYAMNetClassifier:
    YAMNET_CLASSES_PATH = os.path.join(
        os.path.dirname(__file__), 'models', 'yamnet_classes.json'
    )
    
    YAMNET_TO_NOISE_MAP = {
        'Vehicle': 'traffic',
        'Motor vehicle (road)': 'traffic',
        'Car': 'traffic',
        'Truck': 'traffic',
        'Bus': 'traffic',
        'Motorcycle': 'traffic',
        'Traffic noise, roadway noise': 'traffic',
        'Car passing by': 'traffic',
        'Race car, auto racing': 'traffic',
        
        'Construction': 'construction',
        'Power tool': 'construction',
        'Drill': 'construction',
        'Jackhammer': 'construction',
        'Hammer': 'construction',
        'Saw': 'construction',
        'Grinding': 'construction',
        'Sanding': 'construction',
        'Chainsaw': 'construction',
        'Lawn mower': 'construction',
        
        'Siren': 'horn',
        'Vehicle horn, car horn, honking': 'horn',
        'Fire engine, fire truck (siren)': 'horn',
        'Police car (siren)': 'horn',
        'Ambulance (siren)': 'horn',
        'Civil defense siren': 'horn',
        'Alarm': 'horn',
        'Buzzer': 'horn',
        'Smoke detector, smoke alarm': 'horn',
        
        'Speech': 'ambient',
        'Conversation': 'ambient',
        'Laughter': 'ambient',
        'Singing': 'ambient',
        'Music': 'ambient',
        'Musical instrument': 'ambient',
        'Bird': 'ambient',
        'Bird vocalization, bird call, bird song': 'ambient',
        'Chirp, tweet': 'ambient',
        'Dog': 'ambient',
        'Cat': 'ambient',
        'Water': 'ambient',
        'Rain': 'ambient',
        'Wind': 'ambient',
        'Stream': 'ambient',
        'Waves, surf': 'ambient',
        'Ocean': 'ambient',
        'Fire': 'ambient',
        'Crackling fire': 'ambient',
        'White noise': 'ambient',
        'Pink noise': 'ambient',
        'Environmental noise': 'ambient',
        'Background noise': 'ambient',
        'Ambient': 'ambient',
        'Silence': 'ambient'
    }
    
    NOISE_TYPES = ['traffic', 'construction', 'horn', 'ambient', 'unknown']
    
    NOISE_NAMES = {
        'traffic': '交通噪声',
        'construction': '施工噪声',
        'horn': '鸣笛噪声',
        'ambient': '环境噪声',
        'unknown': '未知噪声'
    }

    def __init__(self, 
                 model_path: Optional[str] = None,
                 classes_path: Optional[str] = None,
                 sample_rate: int = 16000,
                 num_threads: int = 2,
                 enable_heuristic_fallback: bool = True,
                 logger: Optional[logging.Logger] = None):
        
        self.sample_rate = sample_rate
        self.num_threads = num_threads
        self.enable_heuristic_fallback = enable_heuristic_fallback
        self.logger = logger or logging.getLogger(__name__)
        
        self.model_path = model_path or self._get_default_model_path()
        self.classes_path = classes_path or self.YAMNET_CLASSES_PATH
        
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self.yamnet_classes = None
        self.use_tflite = False
        
        self._load_classes()
        self._load_model()
    
    def _get_default_model_path(self) -> str:
        return os.path.join(
            os.path.dirname(__file__), 'models', 'yamnet.tflite'
        )
    
    def _load_classes(self):
        if os.path.exists(self.classes_path):
            try:
                with open(self.classes_path, 'r', encoding='utf-8') as f:
                    self.yamnet_classes = json.load(f)
                self.logger.info(f"Loaded {len(self.yamnet_classes)} YAMNet classes")
            except Exception as e:
                self.logger.warning(f"Failed to load classes: {e}")
                self.yamnet_classes = []
        else:
            self.logger.warning(f"Classes file not found: {self.classes_path}")
            self.yamnet_classes = []
    
    def _load_model(self):
        if not TFLITE_AVAILABLE:
            self.logger.warning("TensorFlow Lite not available, using heuristic classification only")
            self.use_tflite = False
            return
        
        if not os.path.exists(self.model_path):
            self.logger.warning(f"Model not found: {self.model_path}")
            self.logger.info("Will attempt to download or use fallback")
            self.use_tflite = False
            return
        
        try:
            self.interpreter = tflite.Interpreter(
                model_path=self.model_path,
                num_threads=self.num_threads
            )
            self.interpreter.allocate_tensors()
            
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            
            input_shape = self.input_details[0]['shape']
            self.logger.info(f"YAMNet TFLite model loaded successfully")
            self.logger.info(f"Input shape: {input_shape}")
            self.use_tflite = True
            
        except Exception as e:
            self.logger.error(f"Failed to load TFLite model: {e}")
            self.use_tflite = False
    
    def classify(self, audio_data: np.ndarray) -> Dict:
        if len(audio_data) < self.sample_rate:
            audio_data = np.pad(
                audio_data, 
                (0, self.sample_rate - len(audio_data)),
                mode='constant'
            )
        elif len(audio_data) > self.sample_rate:
            audio_data = audio_data[:self.sample_rate]
        
        audio_data = audio_data.astype(np.float32)
        
        if self.use_tflite and self.interpreter:
            return self._classify_tflite(audio_data)
        elif self.enable_heuristic_fallback:
            return self._classify_heuristic(audio_data)
        else:
            return {
                'noise_type': 'unknown',
                'confidence': 0.0,
                'scores': {nt: 0.2 for nt in self.NOISE_TYPES},
                'method': 'failed'
            }
    
    def _classify_tflite(self, audio_data: np.ndarray) -> Dict:
        try:
            input_index = self.input_details[0]['index']
            self.interpreter.set_tensor(input_index, audio_data)
            
            self.interpreter.invoke()
            
            scores = self.interpreter.get_tensor(self.output_details[0]['index'])
            
            avg_scores = scores.mean(axis=0)
            
            final_scores = {nt: 0.0 for nt in self.NOISE_TYPES}
            
            if self.yamnet_classes and len(self.yamnet_classes) > 0:
                for i, score in enumerate(avg_scores):
                    if i < len(self.yamnet_classes):
                        class_name = self.yamnet_classes[i]
                        mapped_type = self._map_yamnet_class(class_name)
                        final_scores[mapped_type] += score
            else:
                final_scores = self._heuristic_score_distribution(audio_data)
            
            total = sum(final_scores.values())
            if total > 0:
                final_scores = {k: v / total for k, v in final_scores.items()}
            else:
                final_scores = {nt: 0.2 for nt in self.NOISE_TYPES}
            
            predicted_type = max(final_scores, key=final_scores.get)
            confidence = final_scores[predicted_type]
            
            return {
                'noise_type': predicted_type,
                'confidence': confidence,
                'scores': final_scores,
                'method': 'tflite'
            }
            
        except Exception as e:
            self.logger.error(f"TFLite classification error: {e}")
            if self.enable_heuristic_fallback:
                return self._classify_heuristic(audio_data)
            return {
                'noise_type': 'unknown',
                'confidence': 0.0,
                'scores': {nt: 0.2 for nt in self.NOISE_TYPES},
                'method': 'error'
            }
    
    def _map_yamnet_class(self, class_name: str) -> str:
        class_lower = class_name.lower()
        
        for key, value in self.YAMNET_TO_NOISE_MAP.items():
            if key.lower() in class_lower:
                return value
        
        key_words = {
            'traffic': ['traffic', 'vehicle', 'car', 'truck', 'bus', 'motorcycle', 'road'],
            'construction': ['construction', 'drill', 'hammer', 'saw', 'chainsaw', 'power tool'],
            'horn': ['horn', 'siren', 'alarm', 'buzzer', 'honk'],
            'ambient': ['speech', 'voice', 'music', 'bird', 'water', 'wind', 'rain', 'ambient', 'background']
        }
        
        for noise_type, keywords in key_words.items():
            for keyword in keywords:
                if keyword in class_lower:
                    return noise_type
        
        return 'unknown'
    
    def _classify_heuristic(self, audio_data: np.ndarray) -> Dict:
        rms = np.sqrt(np.mean(audio_data ** 2))
        db = 20 * np.log10(rms + 1e-10) + 94
        
        try:
            from scipy.signal import periodogram
            f, Pxx = periodogram(audio_data, fs=self.sample_rate)
            
            low_freq = np.mean(Pxx[(f > 50) & (f < 300)])
            mid_freq = np.mean(Pxx[(f > 300) & (f < 1000)])
            high_freq = np.mean(Pxx[(f > 1000) & (f < 4000)])
            
            total = low_freq + mid_freq + high_freq + 1e-10
            
            scores = {nt: 0.1 for nt in self.NOISE_TYPES}
            
            if db < 50:
                scores['ambient'] = 0.8
            elif high_freq / total > 0.4 and db > 75:
                scores['horn'] = 0.8
            elif low_freq / total > 0.5 and 60 < db < 90:
                scores['traffic'] = 0.7
                scores['construction'] = 0.2
            elif mid_freq / total > 0.3 and db > 70:
                scores['construction'] = 0.75
            else:
                scores['unknown'] = 0.5
                
        except ImportError:
            scores = {
                'traffic': 0.15,
                'construction': 0.15,
                'horn': 0.15,
                'ambient': 0.15,
                'unknown': 0.4
            }
            
            if db > 85:
                scores['horn'] = 0.7
            elif db > 75:
                scores['construction'] = 0.7
            elif db > 60:
                scores['traffic'] = 0.6
            elif db < 50:
                scores['ambient'] = 0.8
        
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}
        
        predicted_type = max(scores, key=scores.get)
        confidence = scores[predicted_type]
        
        return {
            'noise_type': predicted_type,
            'confidence': confidence,
            'scores': scores,
            'method': 'heuristic'
        }
    
    def _heuristic_score_distribution(self, audio_data: np.ndarray) -> Dict:
        result = self._classify_heuristic(audio_data)
        return result['scores']
    
    def get_noise_name(self, noise_type: str) -> str:
        return self.NOISE_NAMES.get(noise_type, noise_type)
    
    def is_using_tflite(self) -> bool:
        return self.use_tflite
    
    def get_available(self) -> bool:
        return self.use_tflite or self.enable_heuristic_fallback


create_classifier = TFLiteYAMNetClassifier

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("Testing TFLite YAMNet Classifier")
    print("=" * 50)
    
    classifier = TFLiteYAMNetClassifier()
    
    print(f"\nTFLite available: {TFLITE_AVAILABLE}")
    print(f"Using TFLite: {classifier.is_using_tflite()}")
    print(f"YAMNet classes loaded: {len(classifier.yamnet_classes) if classifier.yamnet_classes else 0}")
    
    test_audio = np.sin(2 * np.pi * 800 * np.linspace(0, 1, 16000))
    test_audio = test_audio.astype(np.float32)
    test_audio += 0.1 * np.random.randn(16000).astype(np.float32)
    
    result = classifier.classify(test_audio)
    
    print(f"\nClassification result:")
    print(f"  Noise type: {classifier.get_noise_name(result['noise_type'])}")
    print(f"  Confidence: {result['confidence']:.2f}")
    print(f"  Method: {result['method']}")
    print(f"\n  All scores:")
    for nt, score in result['scores'].items():
        print(f"    {classifier.get_noise_name(nt)}: {score:.2f}")
