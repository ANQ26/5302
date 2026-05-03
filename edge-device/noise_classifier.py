import numpy as np
import os
import json


class NoiseClassifier:
    def __init__(self, model_type='yamnet', sample_rate=16000):
        self.model_type = model_type
        self.sample_rate = sample_rate
        self.noise_types = ['traffic', 'construction', 'horn', 'ambient', 'unknown']
        self.noise_names = {
            'traffic': '交通噪声',
            'construction': '施工噪声',
            'horn': '鸣笛噪声',
            'ambient': '环境噪声',
            'unknown': '未知噪声'
        }
        
        self._load_model()
        
    def _load_model(self):
        print(f"Loading {self.model_type} classifier...")
        
        try:
            import tensorflow as tf
            self.has_tf = True
            print("TensorFlow available. Using real inference.")
            
            if self.model_type == 'yamnet':
                self._load_yamnet()
            elif self.model_type == 'mobilenet':
                self._load_mobilenet()
            else:
                self.use_simulation = True
                print(f"Model type {self.model_type} not supported. Using simulation.")
                
        except ImportError:
            self.has_tf = False
            self.use_simulation = True
            print("TensorFlow not available. Using simulated classification.")
            
    def _load_yamnet(self):
        try:
            import tensorflow_hub as hub
            self.model = hub.load('https://tfhub.dev/google/yamnet/1')
            print("YAMNet model loaded from TensorFlow Hub.")
            self.use_simulation = False
        except Exception as e:
            print(f"Failed to load YAMNet: {e}")
            self.use_simulation = True
            
    def _load_mobilenet(self):
        try:
            from tensorflow.keras.applications import MobileNetV3Small
            from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
            import tensorflow as tf
            
            self.base_model = MobileNetV3Small(
                input_shape=(224, 224, 3),
                include_top=False,
                weights='imagenet'
            )
            
            self.custom_classifier = self._build_custom_head()
            print("MobileNetV3 model loaded.")
            self.use_simulation = False
            self.preprocess_input = preprocess_input
            self.tf = tf
            
        except Exception as e:
            print(f"Failed to load MobileNetV3: {e}")
            self.use_simulation = True
            
    def _build_custom_head(self):
        from tensorflow.keras import layers, models
        
        model = models.Sequential([
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(len(self.noise_types), activation='softmax')
        ])
        
        return model
    
    def extract_mfcc(self, audio_data, n_mfcc=13):
        if len(audio_data) < self.sample_rate:
            audio_data = np.pad(audio_data, (0, self.sample_rate - len(audio_data)))
        elif len(audio_data) > self.sample_rate:
            audio_data = audio_data[:self.sample_rate]
            
        try:
            from scipy.signal import stft
            from scipy.fftpack import dct
            
            f, t, Zxx = stft(audio_data, fs=self.sample_rate, nperseg=512, noverlap=256)
            magnitude = np.abs(Zxx)
            
            mel_banks = self._mel_filter_bank(len(f), self.sample_rate)
            mel_spectrogram = np.dot(magnitude.T, mel_banks.T)
            log_mel = np.log(mel_spectrogram + 1e-10)
            
            mfcc = dct(log_mel, type=2, axis=1, norm='ortho')[:, :n_mfcc]
            
            return mfcc
            
        except ImportError:
            return np.zeros((n_mfcc, 10))
            
    def _mel_filter_bank(self, n_freq, sample_rate, n_mels=40):
        f_min = 0
        f_max = sample_rate / 2
        
        mel_min = 2595 * np.log10(1 + f_min / 700)
        mel_max = 2595 * np.log10(1 + f_max / 700)
        
        mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
        hz_points = 700 * (10 ** (mel_points / 2595) - 1)
        
        bin = np.floor((n_freq) * hz_points / sample_rate)
        
        fbank = np.zeros((n_mels, n_freq))
        for m in range(1, n_mels + 1):
            f_m_minus = int(bin[m - 1])
            f_m = int(bin[m])
            f_m_plus = int(bin[m + 1])
            
            for k in range(f_m_minus, f_m):
                fbank[m - 1, k] = (k - bin[m - 1]) / (bin[m] - bin[m - 1])
            for k in range(f_m, f_m_plus):
                fbank[m - 1, k] = (bin[m + 1] - k) / (bin[m + 1] - bin[m])
                
        return fbank
    
    def classify(self, audio_data):
        if self.use_simulation or not self.has_tf:
            return self._simulated_classification(audio_data)
            
        if self.model_type == 'yamnet':
            return self._yamnet_classify(audio_data)
        elif self.model_type == 'mobilenet':
            return self._mobilenet_classify(audio_data)
        else:
            return self._simulated_classification(audio_data)
            
    def _yamnet_classify(self, audio_data):
        try:
            import tensorflow as tf
            
            if len(audio_data) < self.sample_rate:
                audio_data = np.pad(audio_data, (0, self.sample_rate - len(audio_data)))
            elif len(audio_data) > self.sample_rate:
                audio_data = audio_data[:self.sample_rate]
                
            audio_tensor = tf.convert_to_tensor(audio_data, dtype=tf.float32)
            
            scores, embeddings, spectrogram = self.model(audio_tensor)
            
            class_scores = scores.numpy().mean(axis=0)
            
            yamnet_classes = {
                'Vehicle': 'traffic',
                'Motor vehicle (road)': 'traffic',
                'Car': 'traffic',
                'Truck': 'traffic',
                'Traffic noise': 'traffic',
                'Construction': 'construction',
                'Hammer': 'construction',
                'Drill': 'construction',
                'Jackhammer': 'construction',
                'Siren': 'horn',
                'Car horn': 'horn',
                'Vehicle horn': 'horn',
                'Speech': 'ambient',
                'Music': 'ambient',
                'Bird': 'ambient',
                'Wind': 'ambient',
                'Water': 'ambient'
            }
            
            final_scores = {nt: 0.0 for nt in self.noise_types}
            
            yamnet_class_names = self._get_yamnet_classes()
            if yamnet_class_names:
                for i, score in enumerate(class_scores):
                    if i < len(yamnet_class_names):
                        class_name = yamnet_class_names[i]
                        mapped_type = 'unknown'
                        
                        for key, val in yamnet_classes.items():
                            if key.lower() in class_name.lower():
                                mapped_type = val
                                break
                                
                        final_scores[mapped_type] += score
            else:
                final_scores = self._heuristic_classification(audio_data)
                
            total = sum(final_scores.values())
            if total > 0:
                final_scores = {k: v / total for k, v in final_scores.items()}
            else:
                final_scores = self._heuristic_classification(audio_data)
                
            predicted_type = max(final_scores, key=final_scores.get)
            confidence = final_scores[predicted_type]
            
            return {
                'noise_type': predicted_type,
                'confidence': confidence,
                'scores': final_scores
            }
            
        except Exception as e:
            print(f"YAMNet classification error: {e}")
            return self._simulated_classification(audio_data)
            
    def _get_yamnet_classes(self):
        classes_path = os.path.join(os.path.dirname(__file__), 'yamnet_classes.json')
        if os.path.exists(classes_path):
            with open(classes_path, 'r') as f:
                return json.load(f)
        return None
        
    def _heuristic_classification(self, audio_data):
        rms = np.sqrt(np.mean(audio_data ** 2))
        db = 20 * np.log10(rms + 1e-10) + 94
        
        try:
            from scipy.signal import periodogram
            f, Pxx = periodogram(audio_data, fs=self.sample_rate)
            
            low_freq = np.mean(Pxx[(f > 50) & (f < 300)])
            mid_freq = np.mean(Pxx[(f > 300) & (f < 1000)])
            high_freq = np.mean(Pxx[(f > 1000) & (f < 4000)])
            
            total = low_freq + mid_freq + high_freq + 1e-10
            
            if db < 50:
                noise_type = 'ambient'
                confidence = 0.7
            elif high_freq / total > 0.4 and db > 75:
                noise_type = 'horn'
                confidence = 0.75
            elif low_freq / total > 0.5 and 60 < db < 90:
                noise_type = 'traffic'
                confidence = 0.7
            elif mid_freq / total > 0.3 and db > 70:
                noise_type = 'construction'
                confidence = 0.65
            else:
                noise_type = 'unknown'
                confidence = 0.5
                
            scores = {
                'traffic': 0.2,
                'construction': 0.2,
                'horn': 0.2,
                'ambient': 0.2,
                'unknown': 0.2
            }
            scores[noise_type] = confidence
            
            return scores
            
        except ImportError:
            return self._simulated_classification(audio_data)
            
    def _simulated_classification(self, audio_data):
        rms = np.sqrt(np.mean(audio_data ** 2))
        db = 20 * np.log10(rms + 1e-10) + 94
        
        noise_type = 'ambient'
        confidence = 0.6
        
        if db > 85:
            noise_type = 'horn'
            confidence = 0.8
        elif db > 75:
            noise_type = 'construction'
            confidence = 0.75
        elif db > 60:
            noise_type = 'traffic'
            confidence = 0.7
        elif db < 50:
            noise_type = 'ambient'
            confidence = 0.8
            
        scores = {
            'traffic': 0.15,
            'construction': 0.15,
            'horn': 0.15,
            'ambient': 0.15,
            'unknown': 0.1
        }
        scores[noise_type] = confidence
        
        return {
            'noise_type': noise_type,
            'confidence': confidence,
            'scores': scores
        }
    
    def get_noise_name(self, noise_type):
        return self.noise_names.get(noise_type, noise_type)


if __name__ == "__main__":
    classifier = NoiseClassifier()
    
    print("Testing noise classification...")
    
    test_audio = np.sin(2 * np.pi * 800 * np.linspace(0, 1, 16000))
    test_audio += 0.1 * np.random.randn(16000)
    
    result = classifier.classify(test_audio.astype(np.float32))
    
    print(f"Classified as: {classifier.get_noise_name(result['noise_type'])}")
    print(f"Confidence: {result['confidence']:.2f}")
    print(f"All scores:")
    for nt, score in result['scores'].items():
        print(f"  {classifier.get_noise_name(nt)}: {score:.2f}")
