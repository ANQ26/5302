from flask import Flask, jsonify, request, send_file
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import sqlite3
import json
from datetime import datetime, timedelta
import numpy as np
from collections import deque
import threading
import time
import io
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


HAS_PAHO = False
try:
    import paho.mqtt.client as mqtt
    HAS_PAHO = True
except ImportError:
    logger.warning("paho-mqtt not installed. MQTT support will be disabled.")


HAS_CRYPTOGRAPHY = False
try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    import base64
    HAS_CRYPTOGRAPHY = True
except ImportError:
    logger.warning("cryptography not installed. Encryption support will be disabled.")


HAS_JWT = False
try:
    import jwt
    HAS_JWT = True
except ImportError:
    logger.warning("pyjwt not installed. JWT authentication support will be disabled.")


app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

DATABASE = 'noise_monitor.db'
HEATMAP_HISTORY = deque(maxlen=100)

MQTT_CONFIG = {
    'enabled': True,
    'broker_host': os.environ.get('MQTT_HOST', 'localhost'),
    'broker_port': int(os.environ.get('MQTT_PORT', 1883)),
    'username': os.environ.get('MQTT_USERNAME', 'edge_node'),
    'password': os.environ.get('MQTT_PASSWORD', 'edge_secret_2024'),
    'client_id': 'backend_server',
    'encryption_key': os.environ.get('ENCRYPTION_KEY', '32_byte_secret_key_here_123456'),
    'jwt_secret': os.environ.get('JWT_SECRET', 'jwt_signing_secret_key_here')
}

NOISE_TYPES = {
    'traffic': '交通噪声',
    'construction': '施工噪声',
    'horn': '鸣笛噪声',
    'ambient': '环境噪声',
    'unknown': '未知噪声'
}


class SecurityManager:
    def __init__(self, encryption_key: str, jwt_secret: str):
        self.encryption_key = self._derive_key(encryption_key)
        self.jwt_secret = jwt_secret
    
    def _derive_key(self, password: str) -> bytes:
        if HAS_CRYPTOGRAPHY:
            from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
            from cryptography.hazmat.primitives import hashes
            
            salt = b'noise_monitor_salt_2024'
            kdf = PBKDF2HMAC(
                algorithm=hashes.SHA256(),
                length=32,
                salt=salt,
                iterations=100000,
            )
            return kdf.derive(password.encode('utf-8'))
        else:
            import hashlib
            return hashlib.sha256(password.encode('utf-8')).digest()
    
    def decrypt_json(self, encrypted_data: dict) -> dict:
        if not encrypted_data.get('encrypted', False):
            return encrypted_data.get('data', encrypted_data)
        
        if not HAS_CRYPTOGRAPHY:
            logger.warning("Cannot decrypt: cryptography library not available")
            return None
        
        try:
            ciphertext = base64.b64decode(encrypted_data['ciphertext'])
            nonce = base64.b64decode(encrypted_data['nonce'])
            
            aesgcm = AESGCM(self.encryption_key)
            plaintext = aesgcm.decrypt(nonce, ciphertext, None)
            
            return json.loads(plaintext.decode('utf-8'))
        except Exception as e:
            logger.error(f"Decryption error: {e}")
            return None
    
    def verify_signed_payload(self, signed_data: dict) -> tuple:
        try:
            import hmac
            import hashlib
            
            payload = signed_data.get('payload', signed_data)
            signature = signed_data.get('signature')
            
            if signature is None:
                return True, payload
            
            message = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode('utf-8')
            expected_signature = hmac.new(self.encryption_key, message, hashlib.sha256).hexdigest()
            
            if hmac.compare_digest(expected_signature, signature):
                return True, payload
            else:
                logger.warning("Signature verification failed")
                return False, None
                
        except Exception as e:
            logger.error(f"Signature verification error: {e}")
            return True, payload


class MQTTSubscriber:
    def __init__(self, config: dict, security_manager: SecurityManager = None):
        self.config = config
        self.security_manager = security_manager
        self.client = None
        self.is_connected = False
        self._thread = None
    
    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self.is_connected = True
            logger.info(f"Connected to MQTT broker: {self.config['broker_host']}:{self.config['broker_port']}")
            
            topics = [
                'noise/v1/events/#',
                'noise/v1/telemetry/#',
                'noise/v1/status/#'
            ]
            
            for topic in topics:
                client.subscribe(topic, qos=1)
                logger.info(f"Subscribed to topic: {topic}")
        else:
            logger.error(f"MQTT connection failed with code: {rc}")
            self.is_connected = False
    
    def _on_disconnect(self, client, userdata, rc):
        self.is_connected = False
        if rc != 0:
            logger.warning(f"Unexpected MQTT disconnection (code: {rc})")
        else:
            logger.info("MQTT disconnected gracefully")
    
    def _on_message(self, client, userdata, msg):
        try:
            payload = msg.payload.decode('utf-8')
            data = json.loads(payload)
            
            logger.debug(f"Received message on {msg.topic}: {str(data)[:200]}")
            
            if self.security_manager:
                if data.get('encrypted'):
                    data = self.security_manager.decrypt_json(data)
                    if data is None:
                        logger.error("Failed to decrypt message")
                        return
                
                if data.get('signature'):
                    is_valid, data = self.security_manager.verify_signed_payload(data)
                    if not is_valid:
                        logger.error("Invalid signature, discarding message")
                        return
            
            if 'events' in msg.topic:
                self._process_event(data)
            elif 'telemetry' in msg.topic:
                self._process_telemetry(data)
            elif 'status' in msg.topic:
                self._process_status(data)
                
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in message: {e}")
        except Exception as e:
            logger.error(f"Error processing message: {e}", exc_info=True)
    
    def _process_event(self, data: dict):
        with app.app_context():
            receive_noise_data_internal(data)
    
    def _process_telemetry(self, data: dict):
        logger.info(f"Received telemetry from {data.get('node_id')}: {data}")
    
    def _process_status(self, data: dict):
        logger.info(f"Received status from {data.get('node_id')}: {data.get('is_running')}")
    
    def start(self):
        if not HAS_PAHO:
            logger.warning("MQTT not available: paho-mqtt not installed")
            return
        
        if not self.config.get('enabled', True):
            logger.info("MQTT is disabled in configuration")
            return
        
        self.client = mqtt.Client(client_id=self.config['client_id'], clean_session=True)
        
        if self.config.get('username') and self.config.get('password'):
            self.client.username_pw_set(
                self.config['username'],
                self.config['password']
            )
        
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        
        def connect_loop():
            while True:
                try:
                    logger.info(f"Connecting to MQTT broker: {self.config['broker_host']}:{self.config['broker_port']}")
                    self.client.connect(
                        self.config['broker_host'],
                        self.config['broker_port'],
                        keepalive=60
                    )
                    self.client.loop_forever()
                except Exception as e:
                    logger.error(f"MQTT connection error: {e}")
                    time.sleep(5)
        
        self._thread = threading.Thread(target=connect_loop, daemon=True)
        self._thread.start()
        
        logger.info("MQTT subscriber thread started")
    
    def stop(self):
        if self.client:
            self.client.disconnect()
        logger.info("MQTT subscriber stopped")


def get_db():
    conn = sqlite3.connect(DATABASE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS noise_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            node_id TEXT NOT NULL,
            noise_type TEXT NOT NULL,
            confidence REAL,
            db_level REAL,
            latitude REAL,
            longitude REAL,
            location_name TEXT,
            direction REAL,
            classification_scores TEXT
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS nodes (
            id TEXT PRIMARY KEY,
            name TEXT,
            latitude REAL,
            longitude REAL,
            last_seen TEXT,
            status TEXT DEFAULT 'offline'
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS heatmap_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            latitude REAL,
            longitude REAL,
            intensity REAL,
            noise_type TEXT
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            node_id TEXT,
            cpu_percent REAL,
            memory_percent REAL,
            disk_percent REAL,
            uptime_seconds REAL
        )
    ''')
    
    try:
        cursor.execute('ALTER TABLE noise_events ADD COLUMN direction REAL')
    except:
        pass
    
    try:
        cursor.execute('ALTER TABLE noise_events ADD COLUMN classification_scores TEXT')
    except:
        pass
    
    try:
        cursor.execute('ALTER TABLE nodes ADD COLUMN status TEXT DEFAULT "offline"')
    except:
        pass
    
    conn.commit()
    conn.close()

@app.route('/api/noise', methods=['POST'])
def receive_noise_data():
    try:
        data = request.json
        conn = get_db()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO noise_events 
            (timestamp, node_id, noise_type, confidence, db_level, latitude, longitude, location_name, direction, classification_scores)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            data.get('timestamp', datetime.now().isoformat()),
            data.get('node_id', 'unknown'),
            data.get('noise_type', 'unknown'),
            data.get('confidence', 0.0),
            data.get('db_level', 0.0),
            data.get('latitude', 0.0),
            data.get('longitude', 0.0),
            data.get('location_name', ''),
            data.get('direction'),
            json.dumps(data.get('classification_scores', {})) if data.get('classification_scores') else None
        ))
        
        if data.get('latitude') and data.get('longitude'):
            intensity = data.get('db_level', 60) / 120.0
            cursor.execute('''
                INSERT INTO heatmap_data (timestamp, latitude, longitude, intensity, noise_type)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                datetime.now().isoformat(),
                data.get('latitude'),
                data.get('longitude'),
                intensity,
                data.get('noise_type', 'unknown')
            ))
        
        cursor.execute('''
            INSERT OR REPLACE INTO nodes (id, name, latitude, longitude, last_seen, status)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            data.get('node_id', 'unknown'),
            data.get('node_name', data.get('node_id', 'unknown')),
            data.get('latitude', 0.0),
            data.get('longitude', 0.0),
            datetime.now().isoformat(),
            'online'
        ))
        
        conn.commit()
        conn.close()
        
        socketio.emit('noise_event', {
            'node_id': data.get('node_id'),
            'node_name': data.get('node_name'),
            'noise_type': data.get('noise_type'),
            'noise_name': NOISE_TYPES.get(data.get('noise_type'), data.get('noise_type')),
            'db_level': data.get('db_level'),
            'confidence': data.get('confidence'),
            'latitude': data.get('latitude'),
            'longitude': data.get('longitude'),
            'location_name': data.get('location_name'),
            'direction': data.get('direction'),
            'timestamp': data.get('timestamp', datetime.now().isoformat())
        })
        
        return jsonify({'status': 'success'}), 200
    except Exception as e:
        logger.error(f"Error in receive_noise_data: {e}", exc_info=True)
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/nodes', methods=['GET'])
def get_nodes():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM nodes')
    nodes = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return jsonify(nodes)

@app.route('/api/noise/history', methods=['GET'])
def get_noise_history():
    hours = request.args.get('hours', 24, type=int)
    conn = get_db()
    cursor = conn.cursor()
    
    time_threshold = (datetime.now() - timedelta(hours=hours)).isoformat()
    cursor.execute('''
        SELECT * FROM noise_events 
        WHERE timestamp >= ?
        ORDER BY timestamp DESC
    ''', (time_threshold,))
    
    events = [dict(row) for row in cursor.fetchall()]
    
    for event in events:
        if event.get('classification_scores'):
            try:
                event['classification_scores'] = json.loads(event['classification_scores'])
            except:
                event['classification_scores'] = {}
    
    conn.close()
    return jsonify(events)

@app.route('/api/heatmap', methods=['GET'])
def get_heatmap_data():
    hours = request.args.get('hours', 1, type=int)
    conn = get_db()
    cursor = conn.cursor()
    
    time_threshold = (datetime.now() - timedelta(hours=hours)).isoformat()
    cursor.execute('''
        SELECT latitude, longitude, intensity, noise_type, timestamp
        FROM heatmap_data 
        WHERE timestamp >= ?
        ORDER BY timestamp DESC
    ''', (time_threshold,))
    
    data = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return jsonify(data)

@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    hours = request.args.get('hours', 24, type=int)
    conn = get_db()
    cursor = conn.cursor()
    
    time_threshold = (datetime.now() - timedelta(hours=hours)).isoformat()
    
    cursor.execute('''
        SELECT noise_type, COUNT(*) as count, AVG(db_level) as avg_db
        FROM noise_events 
        WHERE timestamp >= ?
        GROUP BY noise_type
    ''', (time_threshold,))
    
    by_type = [dict(row) for row in cursor.fetchall()]
    
    cursor.execute('''
        SELECT AVG(db_level) as avg_db, MAX(db_level) as max_db, COUNT(*) as total_events
        FROM noise_events 
        WHERE timestamp >= ?
    ''', (time_threshold,))
    
    overall = dict(cursor.fetchone())
    conn.close()
    
    return jsonify({
        'by_type': by_type,
        'overall': overall,
        'hours': hours
    })

@app.route('/api/report', methods=['GET'])
def generate_report():
    hours = request.args.get('hours', 24, type=int)
    conn = get_db()
    cursor = conn.cursor()
    
    time_threshold = (datetime.now() - timedelta(hours=hours)).isoformat()
    
    cursor.execute('''
        SELECT noise_type, COUNT(*) as count, AVG(db_level) as avg_db, MAX(db_level) as max_db
        FROM noise_events 
        WHERE timestamp >= ?
        GROUP BY noise_type
    ''', (time_threshold,))
    
    noise_stats = [dict(row) for row in cursor.fetchall()]
    
    cursor.execute('''
        SELECT n.*, 
               (julianday('now') - julianday(n.last_seen)) * 86400 as seconds_since_seen
        FROM nodes n
    ''')
    
    nodes = [dict(row) for row in cursor.fetchall()]
    
    conn.close()
    
    report = {
        'report_id': datetime.now().strftime('%Y%m%d%H%M%S'),
        'generated_at': datetime.now().isoformat(),
        'time_range_hours': hours,
        'summary': {
            'total_events': sum(s['count'] for s in noise_stats),
            'average_db': np.mean([s['avg_db'] for s in noise_stats]) if noise_stats else 0,
            'max_db': max(s['max_db'] for s in noise_stats) if noise_stats else 0,
            'active_nodes': sum(1 for n in nodes if n['seconds_since_seen'] < 300)
        },
        'noise_distribution': noise_stats,
        'nodes_status': nodes
    }
    
    return jsonify(report)

@app.route('/api/report/download', methods=['GET'])
def download_report():
    report_data = generate_report().get_json()
    
    report_text = f"""
================================================================================
                    环境噪声污染监测报告
================================================================================

报告编号: {report_data['report_id']}
生成时间: {report_data['generated_at']}
统计时长: {report_data['time_range_hours']} 小时

--------------------------------------------------------------------------------
                               数据摘要
--------------------------------------------------------------------------------

总事件数: {report_data['summary']['total_events']}
平均分贝: {report_data['summary']['average_db']:.1f} dB
最大分贝: {report_data['summary']['max_db']:.1f} dB
活跃节点数: {report_data['summary']['active_nodes']}

--------------------------------------------------------------------------------
                               噪声类型分布
--------------------------------------------------------------------------------
"""
    
    for noise in report_data['noise_distribution']:
        noise_name = NOISE_TYPES.get(noise['noise_type'], noise['noise_type'])
        report_text += f"""
噪声类型: {noise_name}
  事件数: {noise['count']}
  平均分贝: {noise['avg_db']:.1f} dB
  最大分贝: {noise['max_db']:.1f} dB
"""
    
    report_text += f"""
--------------------------------------------------------------------------------
                               节点状态
--------------------------------------------------------------------------------
"""
    
    for node in report_data['nodes_status']:
        status = '在线' if node['seconds_since_seen'] < 300 else '离线'
        report_text += f"""
节点ID: {node['id']}
  名称: {node['name']}
  位置: ({node['latitude']:.6f}, {node['longitude']:.6f})
  状态: {status}
  最后活跃: {node['last_seen']}
"""
    
    report_text += f"""
================================================================================
                              报告结束
================================================================================
"""
    
    output = io.BytesIO()
    output.write(report_text.encode('utf-8'))
    output.seek(0)
    
    return send_file(
        output,
        as_attachment=True,
        download_name=f'noise_report_{report_data["report_id"]}.txt',
        mimetype='text/plain'
    )

@socketio.on('connect')
def handle_connect():
    logger.info('Client connected')
    emit('connected', {'status': 'connected'})

@socketio.on('disconnect')
def handle_disconnect():
    logger.info('Client disconnected')

def generate_simulated_data():
    import random
    
    nodes = [
        {'id': 'node_001', 'name': '主干道节点', 'lat': 31.230416, 'lon': 121.473701},
        {'id': 'node_002', 'name': '居民区节点', 'lat': 31.232416, 'lon': 121.475701},
        {'id': 'node_003', 'name': '商业区节点', 'lat': 31.228416, 'lon': 121.471701},
        {'id': 'node_004', 'name': '工业区节点', 'lat': 31.234416, 'lon': 121.469701}
    ]
    
    noise_types = ['traffic', 'construction', 'horn', 'ambient']
    
    while True:
        time.sleep(random.uniform(1, 3))
        
        node = random.choice(nodes)
        noise_type = random.choice(noise_types)
        confidence = random.uniform(0.7, 0.98)
        
        if noise_type == 'traffic':
            db_level = random.uniform(70, 90)
        elif noise_type == 'construction':
            db_level = random.uniform(80, 100)
        elif noise_type == 'horn':
            db_level = random.uniform(85, 105)
        else:
            db_level = random.uniform(40, 60)
        
        lat_offset = random.uniform(-0.001, 0.001)
        lon_offset = random.uniform(-0.001, 0.001)
        direction = random.uniform(0, 360)
        
        scores = {
            'traffic': 0.1,
            'construction': 0.1,
            'horn': 0.1,
            'ambient': 0.1,
            'unknown': 0.1
        }
        scores[noise_type] = confidence
        
        event_data = {
            'timestamp': datetime.now().isoformat(),
            'node_id': node['id'],
            'node_name': node['name'],
            'noise_type': noise_type,
            'confidence': confidence,
            'db_level': db_level,
            'latitude': node['lat'] + lat_offset,
            'longitude': node['lon'] + lon_offset,
            'location_name': node['name'],
            'direction': round(direction, 1),
            'classification_scores': scores
        }
        
        with app.app_context():
            receive_noise_data_internal(event_data)

def receive_noise_data_internal(data):
    try:
        conn = get_db()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO noise_events 
            (timestamp, node_id, noise_type, confidence, db_level, latitude, longitude, location_name, direction, classification_scores)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            data.get('timestamp', datetime.now().isoformat()),
            data.get('node_id', 'unknown'),
            data.get('noise_type', 'unknown'),
            data.get('confidence', 0.0),
            data.get('db_level', 0.0),
            data.get('latitude', 0.0),
            data.get('longitude', 0.0),
            data.get('location_name', ''),
            data.get('direction'),
            json.dumps(data.get('classification_scores', {})) if data.get('classification_scores') else None
        ))
        
        if data.get('latitude') and data.get('longitude'):
            intensity = data.get('db_level', 60) / 120.0
            cursor.execute('''
                INSERT INTO heatmap_data (timestamp, latitude, longitude, intensity, noise_type)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                datetime.now().isoformat(),
                data.get('latitude'),
                data.get('longitude'),
                intensity,
                data.get('noise_type', 'unknown')
            ))
        
        cursor.execute('''
            INSERT OR REPLACE INTO nodes (id, name, latitude, longitude, last_seen, status)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            data.get('node_id', 'unknown'),
            data.get('node_name', data.get('node_id', 'unknown')),
            data.get('latitude', 0.0),
            data.get('longitude', 0.0),
            datetime.now().isoformat(),
            'online'
        ))
        
        conn.commit()
        conn.close()
        
        socketio.emit('noise_event', {
            'node_id': data.get('node_id'),
            'node_name': data.get('node_name'),
            'noise_type': data.get('noise_type'),
            'noise_name': NOISE_TYPES.get(data.get('noise_type'), data.get('noise_type')),
            'db_level': data.get('db_level'),
            'confidence': data.get('confidence'),
            'latitude': data.get('latitude'),
            'longitude': data.get('longitude'),
            'location_name': data.get('location_name'),
            'direction': data.get('direction'),
            'timestamp': data.get('timestamp')
        })
        
    except Exception as e:
        logger.error(f"Error in internal data processing: {e}", exc_info=True)


mqtt_subscriber = None
security_manager = None

if __name__ == '__main__':
    init_db()
    
    security_manager = SecurityManager(
        MQTT_CONFIG['encryption_key'],
        MQTT_CONFIG['jwt_secret']
    )
    
    mqtt_subscriber = MQTTSubscriber(MQTT_CONFIG, security_manager)
    mqtt_subscriber.start()
    
    sim_thread = threading.Thread(target=generate_simulated_data, daemon=True)
    sim_thread.start()
    
    logger.info("=" * 60)
    logger.info("  Noise Monitoring Server")
    logger.info("=" * 60)
    logger.info(f"  HTTP API: http://localhost:5000")
    logger.info(f"  WebSocket: ws://localhost:5000")
    logger.info(f"  MQTT Broker: {MQTT_CONFIG['broker_host']}:{MQTT_CONFIG['broker_port']}")
    logger.info("=" * 60)
    
    socketio.run(app, host='0.0.0.0', port=5000, debug=True, use_reloader=False)
