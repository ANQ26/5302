import numpy as np
import time
import threading
import logging
import os
import sys
import json
import argparse
from typing import Dict, Optional, Any, List
from datetime import datetime
from pathlib import Path
from logging.handlers import RotatingFileHandler


from config_manager import ConfigManager, get_config
from audio_manager import create_audio_capture, create_mic_array, MultiChannelAudioCapture, MicrophoneArrayManager
from audio_preprocessor import create_preprocessor, AudioPreprocessor, NoiseReductionMethod
from tflite_classifier import TFLiteYAMNetClassifier, create_classifier
from tdoa_localizer import EnhancedTDOALocalizer, ArrayType, TDOAResult
from mqtt_communicator import MQTTCommunicator, MQTTStatus
from security_manager import SecurityManager, create_security_manager
from local_storage import LocalStorage, create_storage, NoiseEvent, EventStatus
from health_monitor import HealthMonitor, create_health_monitor, HealthStatus


class EnhancedEdgeNode:
    def __init__(self, config: Optional[Dict] = None, config_path: Optional[str] = None):
        self._setup_signal_handlers()
        
        self.config_manager = ConfigManager(config_path=config_path)
        self.config = config or self.config_manager.all
        
        self._setup_logging()
        
        self.node_id = self.config_manager.get('node.id', f'node_{os.getpid()}')
        self.node_name = self.config_manager.get('node.name', 'Default Node')
        self.latitude = self.config_manager.get('node.latitude', 0.0)
        self.longitude = self.config_manager.get('node.longitude', 0.0)
        self.location_name = self.config_manager.get('node.location_name', '')
        
        self.db_threshold = self.config_manager.get('detection.db_threshold', 45.0)
        self.min_confidence = self.config_manager.get('detection.min_confidence', 0.6)
        self.detection_interval = self.config_manager.get('detection.detection_interval', 0.5)
        self.cooldown_seconds = self.config_manager.get('detection.cooldown_seconds', 2.0)
        
        self.is_running = False
        self._process_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        
        self._last_event_time = 0.0
        self._last_noise_type = None
        self._consecutive_events = 0
        
        self._start_time = time.time()
        
        self.stats = {
            'total_events': 0,
            'by_type': {},
            'avg_db': 0.0,
            'max_db': 0.0,
            'last_event': None
        }
        
        self.audio_capture: Optional[MultiChannelAudioCapture] = None
        self.mic_array: Optional[MicrophoneArrayManager] = None
        self.preprocessor: Optional[AudioPreprocessor] = None
        self.classifier: Optional[TFLiteYAMNetClassifier] = None
        self.tdoa_localizer: Optional[EnhancedTDOALocalizer] = None
        self.mqtt_communicator: Optional[MQTTCommunicator] = None
        self.security_manager: Optional[SecurityManager] = None
        self.local_storage: Optional[LocalStorage] = None
        self.health_monitor: Optional[HealthMonitor] = None
        
        self._initialize_modules()
        
        self.logger.info(
            f"EnhancedEdgeNode initialized: {self.node_id} ({self.node_name})"
        )
        self.logger.info(f"Location: ({self.latitude}, {self.longitude}) - {self.location_name}")
    
    def _setup_signal_handlers(self):
        try:
            import signal
            
            def signal_handler(signum, frame):
                self.logger.info(f"Received signal {signum}, stopping...")
                self.stop()
                sys.exit(0)
            
            signal.signal(signal.SIGINT, signal_handler)
            signal.signal(signal.SIGTERM, signal_handler)
        except Exception as e:
            pass
    
    def _setup_logging(self):
        log_config = self.config_manager.get_logging_config()
        log_level_str = log_config.get('level', 'INFO')
        log_level = getattr(logging, log_level_str.upper(), logging.INFO)
        
        self.logger = logging.getLogger(f'edge_node.{self.node_id}')
        self.logger.setLevel(log_level)
        self.logger.propagate = False
        
        formatter = logging.Formatter(
            log_config.get('format', 
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        )
        
        if log_config.get('enable_console', True):
            console_handler = logging.StreamHandler()
            console_handler.setLevel(log_level)
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)
        
        if log_config.get('file_enabled', True):
            log_path = log_config.get('file_path', 'logs/node.log')
            try:
                log_dir = os.path.dirname(log_path)
                if log_dir and not os.path.exists(log_dir):
                    os.makedirs(log_dir, exist_ok=True)
                
                file_handler = RotatingFileHandler(
                    log_path,
                    maxBytes=log_config.get('max_file_size_mb', 50) * 1024 * 1024,
                    backupCount=log_config.get('backup_count', 5),
                    encoding='utf-8'
                )
                file_handler.setLevel(log_level)
                file_handler.setFormatter(formatter)
                self.logger.addHandler(file_handler)
                
            except Exception as e:
                self.logger.warning(f"Failed to setup file logging: {e}")
    
    def _initialize_modules(self):
        self.logger.info("Initializing modules...")
        
        self.audio_capture = create_audio_capture(self.config, self.logger)
        
        mic_enabled = self.config_manager.get('microphone_array.enabled', True)
        if mic_enabled:
            self.mic_array = create_mic_array(self.config, self.logger)
            
            array_type_str = self.config_manager.get('microphone_array.array_type', 'circular')
            array_type = ArrayType.CIRCULAR
            if array_type_str == 'linear':
                array_type = ArrayType.LINEAR
            elif array_type_str == 'square':
                array_type = ArrayType.SQUARE
            elif array_type_str == 'triangular':
                array_type = ArrayType.TRIANGULAR
            
            self.tdoa_localizer = EnhancedTDOALocalizer(
                num_mics=self.config_manager.get('microphone_array.num_mics', 4),
                spacing_meters=self.config_manager.get('microphone_array.spacing_meters', 0.1),
                sample_rate=self.config_manager.get('audio.sample_rate', 16000),
                speed_of_sound=self.config_manager.get('microphone_array.speed_of_sound', 343.0),
                array_type=array_type,
                logger=self.logger
            )
        
        preproc_config = self.config_manager.get_preprocessing_config()
        if preproc_config.get('enabled', True):
            self.preprocessor = create_preprocessor(
                preproc_config,
                sample_rate=self.config_manager.get('audio.sample_rate', 16000),
                logger=self.logger
            )
        
        class_config = self.config_manager.get_classification_config()
        self.classifier = TFLiteYAMNetClassifier(
            model_path=class_config.get('model_path'),
            classes_path=class_config.get('classes_path'),
            sample_rate=self.config_manager.get('audio.sample_rate', 16000),
            num_threads=class_config.get('num_threads', 2),
            enable_heuristic_fallback=class_config.get('enable_heuristic_fallback', True),
            logger=self.logger
        )
        
        mqtt_config = self.config_manager.get_mqtt_config()
        if mqtt_config.get('enabled', True):
            client_id = mqtt_config.get('client_id', f'noise_node_{self.node_id}')
            client_id = client_id.replace('${node_id}', self.node_id)
            
            self.mqtt_communicator = MQTTCommunicator(
                broker_host=mqtt_config.get('broker_host', 'localhost'),
                broker_port=mqtt_config.get('broker_port', 1883),
                client_id=client_id,
                username=mqtt_config.get('username'),
                password=mqtt_config.get('password'),
                use_tls=mqtt_config.get('use_tls', False),
                keepalive=mqtt_config.get('keepalive', 60),
                qos=mqtt_config.get('qos', 1),
                max_cache_size_mb=self.config_manager.get('cache.max_size_mb', 100),
                max_cache_age_hours=self.config_manager.get('cache.max_age_hours', 24),
                flush_interval_seconds=self.config_manager.get('cache.flush_interval_seconds', 5),
                logger=self.logger
            )
            
            command_topic = self.config_manager.get_topic('commands')
            if command_topic:
                self.mqtt_communicator.subscribe(command_topic, self._on_command_message)
        
        security_config = self.config_manager.get_security_config()
        if security_config.get('encryption', {}).get('enabled', True):
            self.security_manager = create_security_manager(self.config, self.logger)
            
            if self.security_manager.enable_authentication:
                token = self.security_manager.generate_token(self.node_id)
                if token:
                    self.logger.info("JWT token generated for authentication")
        
        self.local_storage = create_storage(self.config, self.logger)
        
        health_config = self.config_manager.get_health_config()
        if health_config.get('enabled', True):
            self.health_monitor = create_health_monitor(self.config, self.logger)
            
            self.health_monitor.register_callback('warning', self._on_health_warning)
            self.health_monitor.register_callback('critical', self._on_health_critical)
            self.health_monitor.register_callback('metrics', self._on_health_metrics)
        
        self.logger.info("All modules initialized")
    
    def _on_command_message(self, topic: str, data: Any):
        self.logger.info(f"Received command on {topic}: {data}")
        
        try:
            if isinstance(data, dict):
                command = data.get('command')
                
                if command == 'get_status':
                    self._publish_status()
                elif command == 'get_statistics':
                    self._publish_statistics()
                elif command == 'restart':
                    self.logger.warning("Restart command received")
                elif command == 'calibrate':
                    self._calibrate_noise_floor()
                elif command == 'flush_cache':
                    if self.mqtt_communicator:
                        self.logger.info("Manual cache flush requested")
        except Exception as e:
            self.logger.error(f"Error processing command: {e}")
    
    def _on_health_warning(self, result):
        self.logger.warning(f"Health warning: {result.warnings}")
        self._publish_telemetry()
    
    def _on_health_critical(self, result):
        self.logger.critical(f"Health critical: {result.criticals}")
        self._publish_telemetry()
    
    def _on_health_metrics(self, metrics):
        if self.local_storage:
            try:
                self.local_storage.store_telemetry(
                    node_id=self.node_id,
                    cpu_percent=metrics.cpu_percent,
                    memory_percent=metrics.memory_percent,
                    disk_percent=metrics.disk_percent,
                    network_bytes_sent=metrics.network_bytes_sent,
                    network_bytes_recv=metrics.network_bytes_recv,
                    temperature=metrics.cpu_temperature,
                    uptime_seconds=metrics.uptime_seconds
                )
            except Exception as e:
                self.logger.debug(f"Failed to store telemetry: {e}")
    
    def _calibrate_noise_floor(self):
        if self.preprocessor:
            self.preprocessor.reset_noise_floor()
            self.logger.info("Noise floor calibration started")
            
            def estimate_noise():
                for _ in range(5):
                    chunk = self.audio_capture.get_audio_chunk(duration_seconds=0.5)
                    if chunk and self.preprocessor:
                        self.preprocessor.estimate_noise_floor(chunk.data)
                    time.sleep(0.1)
                self.logger.info("Noise floor calibration complete")
            
            threading.Thread(target=estimate_noise, daemon=True).start()
    
    def _publish_status(self):
        if not self.mqtt_communicator:
            return
        
        status_topic = self.config_manager.get_topic('status')
        if not status_topic:
            return
        
        status = self.get_status()
        self.mqtt_communicator.publish(status_topic, status)
    
    def _publish_statistics(self):
        if not self.mqtt_communicator or not self.local_storage:
            return
        
        telemetry_topic = self.config_manager.get_topic('telemetry')
        if not telemetry_topic:
            return
        
        stats = self.local_storage.get_statistics(hours=24)
        stats['node_id'] = self.node_id
        stats['timestamp'] = time.time()
        
        self.mqtt_communicator.publish(telemetry_topic, stats)
    
    def _publish_telemetry(self):
        if not self.mqtt_communicator or not self.health_monitor:
            return
        
        telemetry_topic = self.config_manager.get_topic('telemetry')
        if not telemetry_topic:
            return
        
        metrics = self.health_monitor.get_last_metrics()
        if metrics:
            telemetry = {
                'node_id': self.node_id,
                'timestamp': time.time(),
                'type': 'telemetry',
                'cpu_percent': metrics.cpu_percent,
                'memory_percent': metrics.memory_percent,
                'disk_percent': metrics.disk_percent,
                'uptime_seconds': time.time() - self._start_time
            }
            
            self.mqtt_communicator.publish(telemetry_topic, telemetry)
    
    def start(self):
        self.logger.info(f"Starting Edge Node: {self.node_id}")
        
        if self.audio_capture:
            self.audio_capture.start()
        
        if self.mqtt_communicator:
            self.logger.info("Connecting to MQTT broker...")
            mqtt_connected = self.mqtt_communicator.connect()
            if mqtt_connected:
                self.logger.info("MQTT connected")
            else:
                self.logger.warning("MQTT connection failed - will cache messages")
        
        if self.health_monitor:
            self.health_monitor.start()
        
        self.is_running = True
        self._process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._process_thread.start()
        
        self.logger.info(f"Edge Node {self.node_id} started successfully!")
        self._publish_status()
    
    def stop(self):
        self.logger.info(f"Stopping Edge Node: {self.node_id}")
        
        self.is_running = False
        
        if self._process_thread and self._process_thread.is_alive():
            self._process_thread.join(timeout=10)
        
        if self.health_monitor:
            self.health_monitor.stop()
        
        if self.mqtt_communicator:
            self.mqtt_communicator.disconnect()
        
        if self.audio_capture:
            self.audio_capture.stop()
        
        self.logger.info(f"Edge Node {self.node_id} stopped.")
    
    def _process_loop(self):
        self.logger.info("Processing loop started")
        
        if self.preprocessor:
            self.logger.info("Estimating initial noise floor...")
            for _ in range(5):
                chunk = self.audio_capture.get_audio_chunk(duration_seconds=0.5)
                if chunk:
                    self.preprocessor.estimate_noise_floor(chunk.data)
                time.sleep(0.1)
            self.logger.info("Noise floor estimation complete")
        
        while self.is_running:
            try:
                capture_duration = self.config_manager.get('audio.capture_duration', 1.0)
                chunk = self.audio_capture.get_audio_chunk(duration_seconds=capture_duration)
                
                if chunk is None:
                    time.sleep(0.1)
                    continue
                
                if chunk.db_level is None or chunk.db_level < self.db_threshold:
                    time.sleep(self.detection_interval)
                    continue
                
                processed_audio = chunk.data
                if self.preprocessor:
                    processed_audio = self.preprocessor.process(chunk.data)
                
                classification = self.classifier.classify(processed_audio)
                noise_type = classification['noise_type']
                confidence = classification['confidence']
                scores = classification.get('scores', {})
                
                if confidence < self.min_confidence and noise_type != 'ambient':
                    time.sleep(self.detection_interval)
                    continue
                
                direction = self._estimate_direction(processed_audio, chunk.db_level)
                
                event_id = f"{self.node_id}_{int(time.time() * 1000)}"
                
                event = NoiseEvent(
                    id=event_id,
                    timestamp=time.time(),
                    node_id=self.node_id,
                    node_name=self.node_name,
                    noise_type=noise_type,
                    confidence=confidence,
                    db_level=chunk.db_level,
                    latitude=self.latitude,
                    longitude=self.longitude,
                    location_name=self.location_name,
                    direction=direction,
                    classification_scores=scores,
                    status=EventStatus.PENDING.value,
                    metadata={
                        'classification_method': classification.get('method', 'unknown'),
                        'audio_rms': chunk.rms_level,
                        'processed': self.preprocessor is not None
                    }
                )
                
                self._handle_event(event)
                
                time.sleep(self.detection_interval)
                
            except Exception as e:
                self.logger.error(f"Error in processing loop: {e}", exc_info=True)
                time.sleep(1)
    
    def _estimate_direction(self, audio_data: np.ndarray, db_level: float) -> Optional[float]:
        if not self.tdoa_localizer or not self.mic_array:
            return None
        
        try:
            current_time = time.time()
            if current_time - self._last_event_time < self.cooldown_seconds:
                return None
            
            simulated_direction = np.random.uniform(0, 360)
            
            signals = self.mic_array.simulate_array_signals(
                source_direction_degrees=simulated_direction,
                source_distance=15.0,
                base_frequency=np.random.uniform(200, 1000),
                duration=0.5,
                snr_db=max(10, db_level - 40)
            )
            
            result = self.tdoa_localizer.localize(signals)
            
            self.logger.debug(
                f"TDOA localization: estimated={result.direction_degrees:.1f}°, "
                f"confidence={result.confidence:.2f}, method={result.method}"
            )
            
            return round(result.direction_degrees, 1)
            
        except Exception as e:
            self.logger.debug(f"TDOA estimation error: {e}")
            return None
    
    def _handle_event(self, event: NoiseEvent):
        with self._lock:
            self.stats['total_events'] += 1
            self.stats['by_type'][event.noise_type] = self.stats['by_type'].get(event.noise_type, 0) + 1
            
            n = self.stats['total_events']
            self.stats['avg_db'] = (
                (self.stats['avg_db'] * (n - 1) + event.db_level) / n
            )
            self.stats['max_db'] = max(self.stats['max_db'], event.db_level)
            self.stats['last_event'] = event.to_dict()
            
            self._last_event_time = time.time()
            self._last_noise_type = event.noise_type
        
        noise_name = self.classifier.get_noise_name(event.noise_type)
        self.logger.info(
            f"[{self.node_id}] {noise_name} "
            f"({event.db_level:.1f}dB, conf={event.confidence:.2f})"
            + (f", dir={event.direction}°" if event.direction else "")
        )
        
        if self.local_storage:
            self.local_storage.store_event(event)
        
        self._publish_event(event)
    
    def _publish_event(self, event: NoiseEvent):
        if not self.mqtt_communicator:
            return
        
        event_topic = self.config_manager.get_topic('events')
        if not event_topic:
            return
        
        event_payload = event.to_dict()
        
        if self.security_manager and self.security_manager.enable_encryption:
            event_payload = self.security_manager.encrypt_json(event_payload)
        
        if self.security_manager and self.security_manager.enable_authentication:
            event_payload = self.security_manager.sign_payload(event_payload)
        
        success = self.mqtt_communicator.publish(event_topic, event_payload)
        
        if success and self.local_storage:
            self.local_storage.update_event_status(
                event.id, 
                EventStatus.SENT.value,
                sent_at=time.time()
            )
    
    def get_status(self) -> Dict:
        with self._lock:
            return {
                'node_id': self.node_id,
                'node_name': self.node_name,
                'location': {
                    'latitude': self.latitude,
                    'longitude': self.longitude,
                    'name': self.location_name
                },
                'is_running': self.is_running,
                'uptime_seconds': time.time() - self._start_time,
                'stats': self.stats.copy(),
                'modules': {
                    'audio_capture': self.audio_capture.get_status() if self.audio_capture else None,
                    'classifier': {
                        'using_tflite': self.classifier.is_using_tflite() if self.classifier else False,
                        'available': self.classifier.get_available() if self.classifier else False
                    },
                    'mqtt': self.mqtt_communicator.get_status() if self.mqtt_communicator else None,
                    'storage': self.local_storage.get_status() if self.local_storage else None,
                    'health': self.health_monitor.get_status() if self.health_monitor else None
                },
                'config': {
                    'db_threshold': self.db_threshold,
                    'min_confidence': self.min_confidence,
                    'sample_rate': self.config_manager.get('audio.sample_rate', 16000)
                }
            }
    
    def run_forever(self):
        try:
            while self.is_running:
                time.sleep(1)
        except KeyboardInterrupt:
            self.logger.info("Keyboard interrupt received")
            self.stop()


def create_simulated_nodes(config_path: str = None) -> List[EnhancedEdgeNode]:
    nodes_config = [
        {
            'id': 'node_001',
            'name': '主干道节点',
            'lat': 31.230416,
            'lon': 121.473701
        },
        {
            'id': 'node_002',
            'name': '居民区节点',
            'lat': 31.232416,
            'lon': 121.475701
        },
        {
            'id': 'node_003',
            'name': '商业区节点',
            'lat': 31.228416,
            'lon': 121.471701
        },
        {
            'id': 'node_004',
            'name': '工业区节点',
            'lat': 31.234416,
            'lon': 121.469701
        }
    ]
    
    nodes = []
    for node_info in nodes_config:
        config = {
            'node': {
                'id': node_info['id'],
                'name': node_info['name'],
                'latitude': node_info['lat'],
                'longitude': node_info['lon']
            },
            'simulation': {
                'enabled': True
            }
        }
        
        node = EnhancedEdgeNode(config=config, config_path=config_path)
        nodes.append(node)
    
    return nodes


def main():
    parser = argparse.ArgumentParser(description='Enhanced Edge Noise Monitoring Node')
    parser.add_argument('--config', type=str, default=None, help='Path to config file')
    parser.add_argument('--node-id', type=str, default=None, help='Node ID (overrides config)')
    parser.add_argument('--node-name', type=str, default=None, help='Node name (overrides config)')
    parser.add_argument('--lat', type=float, default=None, help='Latitude (overrides config)')
    parser.add_argument('--lon', type=float, default=None, help='Longitude (overrides config)')
    parser.add_argument('--simulate-all', action='store_true', help='Run all simulated nodes')
    parser.add_argument('--simulate', action='store_true', help='Enable simulation mode')
    
    args = parser.parse_args()
    
    if args.simulate_all:
        print("Starting all simulated nodes...")
        nodes = create_simulated_nodes(config_path=args.config)
        
        for node in nodes:
            node.start()
        
        print(f"\n{len(nodes)} nodes running. Press Ctrl+C to stop.")
        
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping all nodes...")
            for node in nodes:
                node.stop()
    else:
        config_overrides = {}
        
        if args.simulate:
            config_overrides['simulation'] = {'enabled': True}
        
        if args.node_id:
            if 'node' not in config_overrides:
                config_overrides['node'] = {}
            config_overrides['node']['id'] = args.node_id
        
        if args.node_name:
            if 'node' not in config_overrides:
                config_overrides['node'] = {}
            config_overrides['node']['name'] = args.node_name
        
        if args.lat is not None:
            if 'node' not in config_overrides:
                config_overrides['node'] = {}
            config_overrides['node']['latitude'] = args.lat
        
        if args.lon is not None:
            if 'node' not in config_overrides:
                config_overrides['node'] = {}
            config_overrides['node']['longitude'] = args.lon
        
        node = EnhancedEdgeNode(
            config=config_overrides if config_overrides else None,
            config_path=args.config
        )
        
        node.start()
        
        print(f"\nNode {node.node_id} running. Press Ctrl+C to stop.")
        
        try:
            while node.is_running:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping node...")
            node.stop()


if __name__ == "__main__":
    main()
