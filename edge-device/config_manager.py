import json
import os
import logging
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
from pathlib import Path


class ConfigManager:
    _instance = None
    _config: Dict[str, Any] = {}
    _logger: Optional[logging.Logger] = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, config_path: Optional[str] = None, logger: Optional[logging.Logger] = None):
        if self._config and config_path is None:
            return
            
        self._logger = logger or logging.getLogger(__name__)
        
        if config_path:
            self.load_config(config_path)
        else:
            default_paths = [
                os.path.join(os.path.dirname(__file__), 'config.json'),
                '/etc/noise_monitor/config.json',
                os.path.expanduser('~/.noise_monitor/config.json')
            ]
            
            for path in default_paths:
                if os.path.exists(path):
                    self.load_config(path)
                    break
            else:
                self._logger.warning("No config file found, using defaults")
                self._config = self._get_default_config()
    
    def load_config(self, config_path: str) -> bool:
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                self._config = json.load(f)
            
            self._apply_environment_overrides()
            self._validate_config()
            self._logger.info(f"Config loaded from: {config_path}")
            return True
            
        except FileNotFoundError:
            self._logger.error(f"Config file not found: {config_path}")
            return False
        except json.JSONDecodeError as e:
            self._logger.error(f"Invalid JSON in config: {e}")
            return False
        except Exception as e:
            self._logger.error(f"Error loading config: {e}")
            return False
    
    def _apply_environment_overrides(self):
        env_mappings = {
            'NODE_ID': ('node', 'id'),
            'NODE_NAME': ('node', 'name'),
            'LATITUDE': ('node', 'latitude'),
            'LONGITUDE': ('node', 'longitude'),
            
            'MQTT_HOST': ('mqtt', 'broker_host'),
            'MQTT_PORT': ('mqtt', 'broker_port'),
            'MQTT_USERNAME': ('mqtt', 'username'),
            'MQTT_PASSWORD': ('mqtt', 'password'),
            
            'DB_THRESHOLD': ('detection', 'db_threshold'),
            'MIN_CONFIDENCE': ('detection', 'min_confidence'),
            
            'ENCRYPTION_KEY': ('security', 'encryption', 'key'),
            'JWT_SECRET': ('security', 'authentication', 'jwt_secret')
        }
        
        for env_key, config_path in env_mappings.items():
            env_value = os.environ.get(env_key)
            if env_value is not None:
                self._set_nested(config_path, env_value)
                self._logger.debug(f"Config override from env: {env_key}")
    
    def _set_nested(self, keys: tuple, value: Any):
        config = self._config
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        
        last_key = keys[-1]
        if last_key in config:
            original_type = type(config[last_key])
            try:
                if original_type == bool:
                    value = value.lower() in ('true', '1', 'yes')
                elif original_type == int:
                    value = int(value)
                elif original_type == float:
                    value = float(value)
                config[last_key] = value
            except (ValueError, TypeError):
                self._logger.warning(f"Failed to convert env value for {keys}")
    
    def _validate_config(self) -> bool:
        required_sections = ['node', 'audio', 'detection', 'classification', 'mqtt', 'security']
        
        for section in required_sections:
            if section not in self._config:
                self._logger.warning(f"Missing config section: {section}, using defaults")
                self._config[section] = {}
        
        node = self._config.get('node', {})
        if not node.get('id'):
            node['id'] = f"node_{os.getpid()}"
        if not node.get('name'):
            node['name'] = node['id']
        
        security = self._config.get('security', {})
        encryption = security.get('encryption', {})
        if encryption.get('enabled') and not encryption.get('key'):
            self._logger.warning("Encryption enabled but no key set, generating temporary key")
            encryption['key'] = os.urandom(32).hex()
        
        return True
    
    def _get_default_config(self) -> Dict[str, Any]:
        return {
            "node": {
                "id": f"node_{os.getpid()}",
                "name": "Default Node",
                "latitude": 0.0,
                "longitude": 0.0
            },
            "audio": {
                "sample_rate": 16000,
                "channels": 1,
                "chunk_size": 1024
            },
            "detection": {
                "db_threshold": 45.0,
                "min_confidence": 0.6
            },
            "classification": {
                "model_type": "yamnet",
                "use_tflite": True
            },
            "mqtt": {
                "enabled": True,
                "broker_host": "localhost",
                "broker_port": 1883
            },
            "security": {
                "encryption": {
                    "enabled": True,
                    "key": os.urandom(32).hex()
                }
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def get_node_config(self) -> Dict[str, Any]:
        return self._config.get('node', {})
    
    def get_audio_config(self) -> Dict[str, Any]:
        return self._config.get('audio', {})
    
    def get_mqtt_config(self) -> Dict[str, Any]:
        return self._config.get('mqtt', {})
    
    def get_detection_config(self) -> Dict[str, Any]:
        return self._config.get('detection', {})
    
    def get_classification_config(self) -> Dict[str, Any]:
        return self._config.get('classification', {})
    
    def get_security_config(self) -> Dict[str, Any]:
        return self._config.get('security', {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        return self._config.get('logging', {})
    
    def get_health_config(self) -> Dict[str, Any]:
        return self._config.get('health_monitoring', {})
    
    def get_cache_config(self) -> Dict[str, Any]:
        return self._config.get('cache', {})
    
    def get_storage_config(self) -> Dict[str, Any]:
        return self._config.get('storage', {})
    
    def get_preprocessing_config(self) -> Dict[str, Any]:
        return self._config.get('preprocessing', {})
    
    def get_mic_array_config(self) -> Dict[str, Any]:
        return self._config.get('microphone_array', {})
    
    def get_topic(self, topic_type: str) -> str:
        mqtt_config = self.get_mqtt_config()
        topics = mqtt_config.get('topics', {})
        template = topics.get(topic_type, '')
        
        node_id = self.get('node.id', 'unknown')
        return template.replace('${node_id}', node_id)
    
    def __getitem__(self, key: str) -> Any:
        return self.get(key)
    
    @property
    def all(self) -> Dict[str, Any]:
        return self._config.copy()


def get_config() -> ConfigManager:
    return ConfigManager()


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    
    config = ConfigManager()
    
    print("=== Configuration ===")
    print(f"Node ID: {config.get('node.id')}")
    print(f"Node Name: {config.get('node.name')}")
    print(f"Location: ({config.get('node.latitude')}, {config.get('node.longitude')})")
    print()
    print(f"Sample Rate: {config.get('audio.sample_rate')}")
    print(f"DB Threshold: {config.get('detection.db_threshold')}")
    print()
    print(f"MQTT Host: {config.get('mqtt.broker_host')}")
    print(f"MQTT Port: {config.get('mqtt.broker_port')}")
    print()
    print(f"Encryption Enabled: {config.get('security.encryption.enabled')}")
