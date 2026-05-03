import json
import time
import logging
import threading
import queue
from typing import Dict, Optional, Any, Callable, List
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum
import os
import sqlite3


class MQTTStatus(Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"


@dataclass
class CachedMessage:
    id: str
    topic: str
    payload: str
    qos: int
    created_at: float
    retry_count: int = 0
    next_retry_at: float = 0.0


class MQTTCommunicator:
    def __init__(self,
                 broker_host: str = "localhost",
                 broker_port: int = 1883,
                 client_id: str = None,
                 username: str = None,
                 password: str = None,
                 use_tls: bool = False,
                 keepalive: int = 60,
                 qos: int = 1,
                 max_cache_size_mb: int = 100,
                 max_cache_age_hours: int = 24,
                 flush_interval_seconds: int = 5,
                 retry_delay_seconds: int = 30,
                 cache_db_path: str = None,
                 logger: Optional[logging.Logger] = None):
        
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.client_id = client_id or f"edge_node_{int(time.time())}"
        self.username = username
        self.password = password
        self.use_tls = use_tls
        self.keepalive = keepalive
        self.qos = qos
        self.max_cache_size_mb = max_cache_size_mb
        self.max_cache_age_hours = max_cache_age_hours
        self.flush_interval_seconds = flush_interval_seconds
        self.retry_delay_seconds = retry_delay_seconds
        
        self.logger = logger or logging.getLogger(__name__)
        
        self.status = MQTTStatus.DISCONNECTED
        self.client = None
        self._client_initialized = False
        
        self.message_callbacks: Dict[str, List[Callable]] = {}
        
        self.cache_db_path = cache_db_path or os.path.join(
            os.path.dirname(__file__), 'data', 'mqtt_cache.db'
        )
        self._init_cache_db()
        
        self.cache_lock = threading.Lock()
        self.flush_thread = None
        self.is_running = False
        
        self.reconnect_delay = 1
        self.max_reconnect_delay = 60
        
        self.stats = {
            'messages_sent': 0,
            'messages_failed': 0,
            'messages_cached': 0,
            'reconnect_count': 0
        }
    
    def _init_cache_db(self):
        db_dir = os.path.dirname(self.cache_db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)
        
        conn = sqlite3.connect(self.cache_db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS cached_messages (
                id TEXT PRIMARY KEY,
                topic TEXT NOT NULL,
                payload TEXT NOT NULL,
                qos INTEGER DEFAULT 1,
                created_at REAL NOT NULL,
                retry_count INTEGER DEFAULT 0,
                next_retry_at REAL DEFAULT 0
            )
        ''')
        
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_next_retry ON cached_messages(next_retry_at)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_created ON cached_messages(created_at)')
        
        conn.commit()
        conn.close()
        
        self.logger.info(f"Cache database initialized: {self.cache_db_path}")
    
    def _get_client(self):
        if self._client_initialized:
            return self.client
        
        try:
            import paho.mqtt.client as mqtt
            
            self.client = mqtt.Client(client_id=self.client_id, clean_session=True)
            
            if self.username and self.password:
                self.client.username_pw_set(self.username, self.password)
            
            if self.use_tls:
                self.client.tls_set()
            
            self.client.on_connect = self._on_connect
            self.client.on_disconnect = self._on_disconnect
            self.client.on_message = self._on_message
            self.client.on_publish = self._on_publish
            
            self._client_initialized = True
            return self.client
            
        except ImportError:
            self.logger.error("paho-mqtt not installed. Please install: pip install paho-mqtt")
            return None
    
    def connect(self) -> bool:
        client = self._get_client()
        if client is None:
            return False
        
        try:
            self.status = MQTTStatus.CONNECTING
            self.logger.info(f"Connecting to MQTT broker: {self.broker_host}:{self.broker_port}")
            
            client.connect_async(
                self.broker_host,
                self.broker_port,
                self.keepalive
            )
            
            client.loop_start()
            
            timeout = time.time() + 10
            while self.status != MQTTStatus.CONNECTED and time.time() < timeout:
                time.sleep(0.1)
            
            if self.status == MQTTStatus.CONNECTED:
                self.is_running = True
                self._start_flush_thread()
                return True
            else:
                self.logger.error("Connection timeout")
                client.loop_stop()
                self.status = MQTTStatus.DISCONNECTED
                return False
                
        except Exception as e:
            self.logger.error(f"Connection error: {e}")
            self.status = MQTTStatus.DISCONNECTED
            return False
    
    def disconnect(self):
        self.is_running = False
        
        if self.flush_thread and self.flush_thread.is_alive():
            self.flush_thread.join(timeout=10)
        
        if self.client:
            self.client.loop_stop()
            self.client.disconnect()
        
        self.status = MQTTStatus.DISCONNECTED
        self.logger.info("Disconnected from MQTT broker")
    
    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self.status = MQTTStatus.CONNECTED
            self.reconnect_delay = 1
            self.logger.info("Successfully connected to MQTT broker")
            
            for topic in self.message_callbacks.keys():
                client.subscribe(topic, qos=self.qos)
        else:
            self.logger.error(f"Connection failed with code: {rc}")
            self.status = MQTTStatus.DISCONNECTED
    
    def _on_disconnect(self, client, userdata, rc):
        if rc != 0:
            self.logger.warning(f"Unexpected disconnection (code: {rc})")
            self.status = MQTTStatus.RECONNECTING
            self.stats['reconnect_count'] += 1
        else:
            self.status = MQTTStatus.DISCONNECTED
            self.logger.info("Clean disconnection")
    
    def _on_message(self, client, userdata, msg):
        topic = msg.topic
        try:
            payload = msg.payload.decode('utf-8')
            data = json.loads(payload)
        except json.JSONDecodeError:
            data = msg.payload.decode('utf-8')
        except Exception as e:
            self.logger.error(f"Error parsing message: {e}")
            return
        
        self.logger.debug(f"Received message on {topic}: {data}")
        
        if topic in self.message_callbacks:
            for callback in self.message_callbacks[topic]:
                try:
                    callback(topic, data)
                except Exception as e:
                    self.logger.error(f"Error in message callback: {e}")
    
    def _on_publish(self, client, userdata, mid):
        self.stats['messages_sent'] += 1
        self.logger.debug(f"Message published (mid: {mid})")
    
    def subscribe(self, topic: str, callback: Callable[[str, Any], None]):
        if topic not in self.message_callbacks:
            self.message_callbacks[topic] = []
        
        self.message_callbacks[topic].append(callback)
        
        if self.status == MQTTStatus.CONNECTED and self.client:
            self.client.subscribe(topic, qos=self.qos)
        
        self.logger.info(f"Subscribed to topic: {topic}")
    
    def publish(self, topic: str, payload: Dict, qos: int = None) -> bool:
        qos = qos or self.qos
        
        try:
            payload_str = json.dumps(payload, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"Failed to serialize payload: {e}")
            return False
        
        if self.status == MQTTStatus.CONNECTED and self.client:
            try:
                result = self.client.publish(topic, payload_str, qos=qos)
                
                if result.rc == 0:
                    return True
                else:
                    self.logger.warning(f"Publish returned error code: {result.rc}")
            except Exception as e:
                self.logger.error(f"Error publishing message: {e}")
        
        self._cache_message(topic, payload_str, qos)
        return False
    
    def _cache_message(self, topic: str, payload: str, qos: int):
        msg_id = f"{int(time.time() * 1000)}_{os.urandom(4).hex()}"
        
        with self.cache_lock:
            try:
                conn = sqlite3.connect(self.cache_db_path)
                cursor = conn.cursor()
                
                cursor.execute('''
                    INSERT INTO cached_messages 
                    (id, topic, payload, qos, created_at, next_retry_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (msg_id, topic, payload, qos, time.time(), time.time()))
                
                conn.commit()
                conn.close()
                
                self.stats['messages_cached'] += 1
                self.logger.debug(f"Message cached: {topic}")
                
            except Exception as e:
                self.logger.error(f"Failed to cache message: {e}")
                self.stats['messages_failed'] += 1
    
    def _start_flush_thread(self):
        if self.flush_thread and self.flush_thread.is_alive():
            return
        
        self.flush_thread = threading.Thread(target=self._flush_loop, daemon=True)
        self.flush_thread.start()
        self.logger.info("Cache flush thread started")
    
    def _flush_loop(self):
        while self.is_running:
            try:
                self._flush_cached_messages()
                self._cleanup_old_cache()
            except Exception as e:
                self.logger.error(f"Error in flush loop: {e}")
            
            time.sleep(self.flush_interval_seconds)
    
    def _flush_cached_messages(self):
        if self.status != MQTTStatus.CONNECTED:
            return
        
        with self.cache_lock:
            try:
                conn = sqlite3.connect(self.cache_db_path)
                cursor = conn.cursor()
                
                cursor.execute('''
                    SELECT id, topic, payload, qos, retry_count 
                    FROM cached_messages 
                    WHERE next_retry_at <= ?
                    ORDER BY created_at ASC
                    LIMIT 100
                ''', (time.time(),))
                
                rows = cursor.fetchall()
                
                for row in rows:
                    msg_id, topic, payload, qos, retry_count = row
                    
                    try:
                        result = self.client.publish(topic, payload, qos=qos)
                        
                        if result.rc == 0:
                            cursor.execute('DELETE FROM cached_messages WHERE id = ?', (msg_id,))
                            self.logger.debug(f"Flushed cached message: {topic}")
                        else:
                            self._update_retry(cursor, msg_id, retry_count)
                            
                    except Exception as e:
                        self.logger.error(f"Error flushing message: {e}")
                        self._update_retry(cursor, msg_id, retry_count)
                
                conn.commit()
                conn.close()
                
            except Exception as e:
                self.logger.error(f"Error flushing cache: {e}")
    
    def _update_retry(self, cursor, msg_id: str, current_retry: int):
        new_retry = current_retry + 1
        delay = min(self.retry_delay_seconds * (2 ** new_retry), 3600)
        next_retry = time.time() + delay
        
        cursor.execute('''
            UPDATE cached_messages 
            SET retry_count = ?, next_retry_at = ?
            WHERE id = ?
        ''', (new_retry, next_retry, msg_id))
    
    def _cleanup_old_cache(self):
        cutoff_time = time.time() - (self.max_cache_age_hours * 3600)
        
        with self.cache_lock:
            try:
                conn = sqlite3.connect(self.cache_db_path)
                cursor = conn.cursor()
                
                cursor.execute('''
                    DELETE FROM cached_messages 
                    WHERE created_at < ?
                ''', (cutoff_time,))
                
                deleted = cursor.rowcount
                if deleted > 0:
                    self.logger.info(f"Cleaned up {deleted} old cached messages")
                
                conn.commit()
                conn.close()
                
            except Exception as e:
                self.logger.error(f"Error cleaning up cache: {e}")
    
    def get_status(self) -> Dict:
        cached_count = 0
        try:
            conn = sqlite3.connect(self.cache_db_path)
            cursor = conn.cursor()
            cursor.execute('SELECT COUNT(*) FROM cached_messages')
            cached_count = cursor.fetchone()[0]
            conn.close()
        except:
            pass
        
        return {
            'status': self.status.value,
            'broker': f"{self.broker_host}:{self.broker_port}",
            'client_id': self.client_id,
            'stats': self.stats.copy(),
            'cached_messages': cached_count
        }
    
    def wait_for_connection(self, timeout: float = 30.0) -> bool:
        start_time = time.time()
        while self.status != MQTTStatus.CONNECTED and time.time() - start_time < timeout:
            time.sleep(0.1)
        return self.status == MQTTStatus.CONNECTED


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("Testing MQTT Communicator")
    print("=" * 50)
    
    communicator = MQTTCommunicator(
        broker_host="localhost",
        broker_port=1883,
        client_id="test_client",
        username="edge_node",
        password="edge_secret_2024"
    )
    
    def on_message(topic, data):
        print(f"Received on {topic}: {data}")
    
    communicator.subscribe("test/response", on_message)
    
    print("\nAttempting to connect...")
    if communicator.connect():
        print("Connected!")
        
        test_payload = {
            "timestamp": datetime.now().isoformat(),
            "node_id": "test_001",
            "noise_type": "traffic",
            "db_level": 75.5
        }
        
        print(f"\nPublishing test message: {test_payload}")
        success = communicator.publish("test/events", test_payload)
        print(f"Publish success: {success}")
        
        print(f"\nStatus: {communicator.get_status()}")
        
        print("\nWaiting 5 seconds for any responses...")
        time.sleep(5)
        
        communicator.disconnect()
    else:
        print("Connection failed")
        print("\nThis is expected if no MQTT broker is running.")
        print("The communicator will cache messages and retry when connected.")
        
        test_payload = {
            "timestamp": datetime.now().isoformat(),
            "node_id": "test_001",
            "test": "cached_message"
        }
        
        success = communicator.publish("test/cached", test_payload)
        print(f"\nMessage cached: {not success}")
        print(f"Status: {communicator.get_status()}")
