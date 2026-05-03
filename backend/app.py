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

app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

DATABASE = 'noise_monitor.db'
HEATMAP_HISTORY = deque(maxlen=100)

NOISE_TYPES = {
    'traffic': '交通噪声',
    'construction': '施工噪声',
    'horn': '鸣笛噪声',
    'ambient': '环境噪声',
    'unknown': '未知噪声'
}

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
            location_name TEXT
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS nodes (
            id TEXT PRIMARY KEY,
            name TEXT,
            latitude REAL,
            longitude REAL,
            last_seen TEXT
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
            (timestamp, node_id, noise_type, confidence, db_level, latitude, longitude, location_name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            data.get('timestamp', datetime.now().isoformat()),
            data.get('node_id', 'unknown'),
            data.get('noise_type', 'unknown'),
            data.get('confidence', 0.0),
            data.get('db_level', 0.0),
            data.get('latitude', 0.0),
            data.get('longitude', 0.0),
            data.get('location_name', '')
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
            INSERT OR REPLACE INTO nodes (id, name, latitude, longitude, last_seen)
            VALUES (?, ?, ?, ?, ?)
        ''', (
            data.get('node_id', 'unknown'),
            data.get('node_name', data.get('node_id', 'unknown')),
            data.get('latitude', 0.0),
            data.get('longitude', 0.0),
            datetime.now().isoformat()
        ))
        
        conn.commit()
        conn.close()
        
        socketio.emit('noise_event', {
            'node_id': data.get('node_id'),
            'noise_type': data.get('noise_type'),
            'db_level': data.get('db_level'),
            'latitude': data.get('latitude'),
            'longitude': data.get('longitude'),
            'timestamp': data.get('timestamp')
        })
        
        return jsonify({'status': 'success'}), 200
    except Exception as e:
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
    print('Client connected')
    emit('connected', {'status': 'connected'})

@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')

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
        
        event_data = {
            'timestamp': datetime.now().isoformat(),
            'node_id': node['id'],
            'node_name': node['name'],
            'noise_type': noise_type,
            'confidence': confidence,
            'db_level': db_level,
            'latitude': node['lat'] + lat_offset,
            'longitude': node['lon'] + lon_offset,
            'location_name': node['name']
        }
        
        with app.app_context():
            receive_noise_data_internal(event_data)

def receive_noise_data_internal(data):
    try:
        conn = get_db()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO noise_events 
            (timestamp, node_id, noise_type, confidence, db_level, latitude, longitude, location_name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            data.get('timestamp', datetime.now().isoformat()),
            data.get('node_id', 'unknown'),
            data.get('noise_type', 'unknown'),
            data.get('confidence', 0.0),
            data.get('db_level', 0.0),
            data.get('latitude', 0.0),
            data.get('longitude', 0.0),
            data.get('location_name', '')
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
            INSERT OR REPLACE INTO nodes (id, name, latitude, longitude, last_seen)
            VALUES (?, ?, ?, ?, ?)
        ''', (
            data.get('node_id', 'unknown'),
            data.get('node_name', data.get('node_id', 'unknown')),
            data.get('latitude', 0.0),
            data.get('longitude', 0.0),
            datetime.now().isoformat()
        ))
        
        conn.commit()
        conn.close()
        
        socketio.emit('noise_event', {
            'node_id': data.get('node_id'),
            'noise_type': data.get('noise_type'),
            'db_level': data.get('db_level'),
            'latitude': data.get('latitude'),
            'longitude': data.get('longitude'),
            'timestamp': data.get('timestamp')
        })
        
    except Exception as e:
        print(f"Error in internal data processing: {e}")

if __name__ == '__main__':
    init_db()
    
    sim_thread = threading.Thread(target=generate_simulated_data, daemon=True)
    sim_thread.start()
    
    print("Starting Noise Monitoring Server on http://localhost:5000")
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)
