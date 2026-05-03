import sqlite3
import json
import time
import logging
import os
import threading
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum
from contextlib import contextmanager


class EventStatus(Enum):
    PENDING = "pending"
    SENT = "sent"
    FAILED = "failed"
    ARCHIVED = "archived"


@dataclass
class NoiseEvent:
    id: str
    timestamp: float
    node_id: str
    node_name: str
    noise_type: str
    confidence: float
    db_level: float
    latitude: float
    longitude: float
    location_name: str
    direction: Optional[float]
    classification_scores: Dict[str, float]
    status: str = EventStatus.PENDING.value
    sent_at: Optional[float] = None
    retry_count: int = 0
    raw_audio_hash: Optional[str] = None
    audio_features: Optional[Dict] = None
    metadata: Optional[Dict] = None
    
    def to_dict(self) -> Dict:
        return {
            'id': self.id,
            'timestamp': self.timestamp,
            'node_id': self.node_id,
            'node_name': self.node_name,
            'noise_type': self.noise_type,
            'confidence': self.confidence,
            'db_level': self.db_level,
            'latitude': self.latitude,
            'longitude': self.longitude,
            'location_name': self.location_name,
            'direction': self.direction,
            'classification_scores': self.classification_scores,
            'status': self.status,
            'sent_at': self.sent_at,
            'retry_count': self.retry_count,
            'raw_audio_hash': self.raw_audio_hash,
            'audio_features': self.audio_features,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'NoiseEvent':
        return cls(
            id=data.get('id', ''),
            timestamp=data.get('timestamp', time.time()),
            node_id=data.get('node_id', ''),
            node_name=data.get('node_name', ''),
            noise_type=data.get('noise_type', 'unknown'),
            confidence=data.get('confidence', 0.0),
            db_level=data.get('db_level', 0.0),
            latitude=data.get('latitude', 0.0),
            longitude=data.get('longitude', 0.0),
            location_name=data.get('location_name', ''),
            direction=data.get('direction'),
            classification_scores=data.get('classification_scores', {}),
            status=data.get('status', EventStatus.PENDING.value),
            sent_at=data.get('sent_at'),
            retry_count=data.get('retry_count', 0),
            raw_audio_hash=data.get('raw_audio_hash'),
            audio_features=data.get('audio_features'),
            metadata=data.get('metadata')
        )


class LocalStorage:
    def __init__(self,
                 db_path: str = None,
                 max_events_per_hour: int = 1000,
                 retention_days: int = 7,
                 enable_rotation: bool = True,
                 logger: Optional[logging.Logger] = None):
        
        self.logger = logger or logging.getLogger(__name__)
        
        if db_path is None:
            db_path = os.path.join(
                os.path.dirname(__file__), 'data', 'noise_events.db'
            )
        
        self.db_path = db_path
        self.max_events_per_hour = max_events_per_hour
        self.retention_days = retention_days
        self.enable_rotation = enable_rotation
        
        self._lock = threading.Lock()
        self._init_database()
        
        self.logger.info(f"LocalStorage initialized: {db_path}")
    
    def _ensure_dir(self):
        db_dir = os.path.dirname(self.db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)
    
    def _init_database(self):
        self._ensure_dir()
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS noise_events (
                    id TEXT PRIMARY KEY,
                    timestamp REAL NOT NULL,
                    node_id TEXT NOT NULL,
                    node_name TEXT,
                    noise_type TEXT NOT NULL,
                    confidence REAL,
                    db_level REAL,
                    latitude REAL,
                    longitude REAL,
                    location_name TEXT,
                    direction REAL,
                    classification_scores TEXT,
                    status TEXT DEFAULT 'pending',
                    sent_at REAL,
                    retry_count INTEGER DEFAULT 0,
                    raw_audio_hash TEXT,
                    audio_features TEXT,
                    metadata TEXT,
                    created_at REAL DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_timestamp ON noise_events(timestamp)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_status ON noise_events(status)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_node_id ON noise_events(node_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_noise_type ON noise_events(noise_type)')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    node_id TEXT NOT NULL,
                    cpu_percent REAL,
                    memory_percent REAL,
                    disk_percent REAL,
                    network_bytes_sent INTEGER,
                    network_bytes_recv INTEGER,
                    temperature REAL,
                    uptime_seconds REAL,
                    metadata TEXT
                )
            ''')
            
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_telemetry_timestamp ON telemetry(timestamp)')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS system_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    level TEXT,
                    module TEXT,
                    message TEXT,
                    exception TEXT
                )
            ''')
            
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON system_logs(timestamp)')
            
            conn.commit()
            
            self.logger.info("Database tables initialized")
    
    @contextmanager
    def _get_connection(self):
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
            finally:
                conn.close()
    
    def store_event(self, event: NoiseEvent) -> bool:
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    INSERT OR REPLACE INTO noise_events
                    (id, timestamp, node_id, node_name, noise_type, confidence, db_level,
                     latitude, longitude, location_name, direction, classification_scores,
                     status, sent_at, retry_count, raw_audio_hash, audio_features, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    event.id,
                    event.timestamp,
                    event.node_id,
                    event.node_name,
                    event.noise_type,
                    event.confidence,
                    event.db_level,
                    event.latitude,
                    event.longitude,
                    event.location_name,
                    event.direction,
                    json.dumps(event.classification_scores) if event.classification_scores else None,
                    event.status,
                    event.sent_at,
                    event.retry_count,
                    event.raw_audio_hash,
                    json.dumps(event.audio_features) if event.audio_features else None,
                    json.dumps(event.metadata) if event.metadata else None
                ))
                
                conn.commit()
                self.logger.debug(f"Event stored: {event.id}")
                return True
                
        except Exception as e:
            self.logger.error(f"Failed to store event: {e}")
            return False
    
    def get_event(self, event_id: str) -> Optional[NoiseEvent]:
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('SELECT * FROM noise_events WHERE id = ?', (event_id,))
                row = cursor.fetchone()
                
                if row:
                    return self._row_to_event(row)
                return None
                
        except Exception as e:
            self.logger.error(f"Failed to get event: {e}")
            return None
    
    def get_pending_events(self, limit: int = 100) -> List[NoiseEvent]:
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT * FROM noise_events 
                    WHERE status = ? 
                    ORDER BY timestamp ASC 
                    LIMIT ?
                ''', (EventStatus.PENDING.value, limit))
                
                rows = cursor.fetchall()
                return [self._row_to_event(row) for row in rows]
                
        except Exception as e:
            self.logger.error(f"Failed to get pending events: {e}")
            return []
    
    def get_recent_events(self, hours: float = 1.0, limit: int = 1000) -> List[NoiseEvent]:
        cutoff = time.time() - (hours * 3600)
        
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT * FROM noise_events 
                    WHERE timestamp >= ? 
                    ORDER BY timestamp DESC 
                    LIMIT ?
                ''', (cutoff, limit))
                
                rows = cursor.fetchall()
                return [self._row_to_event(row) for row in rows]
                
        except Exception as e:
            self.logger.error(f"Failed to get recent events: {e}")
            return []
    
    def update_event_status(self, event_id: str, status: str, 
                            sent_at: float = None, retry_count: int = None) -> bool:
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                updates = ['status = ?']
                params = [status, event_id]
                
                if sent_at is not None:
                    updates.append('sent_at = ?')
                    params.insert(-1, sent_at)
                
                if retry_count is not None:
                    updates.append('retry_count = ?')
                    params.insert(-1, retry_count)
                
                query = f'UPDATE noise_events SET {", ".join(updates)} WHERE id = ?'
                cursor.execute(query, params)
                
                conn.commit()
                return cursor.rowcount > 0
                
        except Exception as e:
            self.logger.error(f"Failed to update event status: {e}")
            return False
    
    def increment_retry_count(self, event_id: str) -> int:
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    UPDATE noise_events 
                    SET retry_count = retry_count + 1 
                    WHERE id = ?
                ''', (event_id,))
                
                cursor.execute('SELECT retry_count FROM noise_events WHERE id = ?', (event_id,))
                row = cursor.fetchone()
                
                conn.commit()
                
                return row[0] if row else 0
                
        except Exception as e:
            self.logger.error(f"Failed to increment retry count: {e}")
            return 0
    
    def delete_old_events(self, days: int = None) -> int:
        days = days or self.retention_days
        cutoff = time.time() - (days * 24 * 3600)
        
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    DELETE FROM noise_events 
                    WHERE timestamp < ?
                ''', (cutoff,))
                
                deleted = cursor.rowcount
                conn.commit()
                
                if deleted > 0:
                    self.logger.info(f"Deleted {deleted} old events (older than {days} days)")
                
                return deleted
                
        except Exception as e:
            self.logger.error(f"Failed to delete old events: {e}")
            return 0
    
    def get_statistics(self, hours: float = 24.0) -> Dict:
        cutoff = time.time() - (hours * 3600)
        
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    SELECT 
                        COUNT(*) as total_events,
                        AVG(db_level) as avg_db,
                        MAX(db_level) as max_db,
                        MIN(db_level) as min_db
                    FROM noise_events 
                    WHERE timestamp >= ?
                ''', (cutoff,))
                
                row = cursor.fetchone()
                
                cursor.execute('''
                    SELECT noise_type, COUNT(*) as count
                    FROM noise_events 
                    WHERE timestamp >= ?
                    GROUP BY noise_type
                    ORDER BY count DESC
                ''', (cutoff,))
                
                type_counts = {row[0]: row[1] for row in cursor.fetchall()}
                
                cursor.execute('''
                    SELECT status, COUNT(*) as count
                    FROM noise_events 
                    WHERE timestamp >= ?
                    GROUP BY status
                ''', (cutoff,))
                
                status_counts = {row[0]: row[1] for row in cursor.fetchall()}
                
                return {
                    'period_hours': hours,
                    'total_events': row[0] or 0,
                    'avg_db': row[1] or 0.0,
                    'max_db': row[2] or 0.0,
                    'min_db': row[3] or 0.0,
                    'by_type': type_counts,
                    'by_status': status_counts
                }
                
        except Exception as e:
            self.logger.error(f"Failed to get statistics: {e}")
            return {}
    
    def store_telemetry(self,
                        node_id: str,
                        cpu_percent: float = None,
                        memory_percent: float = None,
                        disk_percent: float = None,
                        network_bytes_sent: int = None,
                        network_bytes_recv: int = None,
                        temperature: float = None,
                        uptime_seconds: float = None,
                        metadata: Dict = None) -> bool:
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    INSERT INTO telemetry
                    (timestamp, node_id, cpu_percent, memory_percent, disk_percent,
                     network_bytes_sent, network_bytes_recv, temperature, uptime_seconds, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    time.time(),
                    node_id,
                    cpu_percent,
                    memory_percent,
                    disk_percent,
                    network_bytes_sent,
                    network_bytes_recv,
                    temperature,
                    uptime_seconds,
                    json.dumps(metadata) if metadata else None
                ))
                
                conn.commit()
                return True
                
        except Exception as e:
            self.logger.error(f"Failed to store telemetry: {e}")
            return False
    
    def store_log(self,
                  level: str,
                  module: str,
                  message: str,
                  exception: str = None) -> bool:
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    INSERT INTO system_logs
                    (timestamp, level, module, message, exception)
                    VALUES (?, ?, ?, ?, ?)
                ''', (
                    time.time(),
                    level,
                    module,
                    message,
                    exception
                ))
                
                conn.commit()
                return True
                
        except Exception as e:
            return False
    
    def get_pending_count(self) -> int:
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT COUNT(*) FROM noise_events WHERE status = ?
                ''', (EventStatus.PENDING.value,))
                
                return cursor.fetchone()[0] or 0
                
        except Exception as e:
            self.logger.error(f"Failed to get pending count: {e}")
            return 0
    
    def get_total_count(self) -> int:
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('SELECT COUNT(*) FROM noise_events')
                return cursor.fetchone()[0] or 0
                
        except Exception as e:
            self.logger.error(f"Failed to get total count: {e}")
            return 0
    
    def _row_to_event(self, row) -> NoiseEvent:
        return NoiseEvent(
            id=row['id'],
            timestamp=row['timestamp'],
            node_id=row['node_id'],
            node_name=row['node_name'] or '',
            noise_type=row['noise_type'],
            confidence=row['confidence'] or 0.0,
            db_level=row['db_level'] or 0.0,
            latitude=row['latitude'] or 0.0,
            longitude=row['longitude'] or 0.0,
            location_name=row['location_name'] or '',
            direction=row['direction'],
            classification_scores=json.loads(row['classification_scores']) if row['classification_scores'] else {},
            status=row['status'] or EventStatus.PENDING.value,
            sent_at=row['sent_at'],
            retry_count=row['retry_count'] or 0,
            raw_audio_hash=row['raw_audio_hash'],
            audio_features=json.loads(row['audio_features']) if row['audio_features'] else None,
            metadata=json.loads(row['metadata']) if row['metadata'] else None
        )
    
    def get_status(self) -> Dict:
        return {
            'db_path': self.db_path,
            'total_events': self.get_total_count(),
            'pending_events': self.get_pending_count(),
            'retention_days': self.retention_days,
            'max_events_per_hour': self.max_events_per_hour
        }
    
    def vacuum(self) -> bool:
        try:
            with self._get_connection() as conn:
                conn.execute('VACUUM')
                self.logger.info("Database vacuumed")
                return True
        except Exception as e:
            self.logger.error(f"Failed to vacuum database: {e}")
            return False


def create_storage(config_dict: Dict = None, logger: logging.Logger = None) -> LocalStorage:
    config_dict = config_dict or {}
    storage_config = config_dict.get('storage', {})
    
    return LocalStorage(
        db_path=storage_config.get('db_path'),
        max_events_per_hour=storage_config.get('max_events_per_hour', 1000),
        retention_days=storage_config.get('retention_days', 7),
        enable_rotation=storage_config.get('enable_rotation', True),
        logger=logger
    )


if __name__ == "__main__":
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("Testing LocalStorage")
    print("=" * 50)
    
    storage = LocalStorage(db_path=':memory:')
    
    test_event = NoiseEvent(
        id=f"test_{int(time.time())}",
        timestamp=time.time(),
        node_id='test_001',
        node_name='测试节点',
        noise_type='traffic',
        confidence=0.85,
        db_level=75.5,
        latitude=31.230416,
        longitude=121.473701,
        location_name='上海市黄浦区',
        direction=45.0,
        classification_scores={'traffic': 0.85, 'construction': 0.1, 'ambient': 0.05}
    )
    
    print(f"\nStoring test event: {test_event.id}")
    success = storage.store_event(test_event)
    print(f"Store success: {success}")
    
    print(f"\nTotal events: {storage.get_total_count()}")
    print(f"Pending events: {storage.get_pending_count()}")
    
    pending = storage.get_pending_events()
    print(f"Retrieved pending events: {len(pending)}")
    
    if pending:
        event = pending[0]
        print(f"Event ID: {event.id}")
        print(f"Noise type: {event.noise_type}")
        print(f"DB Level: {event.db_level}")
        
        storage.update_event_status(event.id, EventStatus.SENT.value, sent_at=time.time())
        print(f"Updated status to sent")
    
    stats = storage.get_statistics(hours=24)
    print(f"\nStatistics: {json.dumps(stats, indent=2)}")
    
    print(f"\nStatus: {storage.get_status()}")
