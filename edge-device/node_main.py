import numpy as np
import time
import threading
import requests
import json
from datetime import datetime
import os
import sys

from audio_capture import AudioCapture, MicrophoneArray
from noise_classifier import NoiseClassifier


class EdgeNode:
    def __init__(self, node_id, node_name, latitude, longitude, 
                 server_url='http://localhost:5000', sample_rate=16000):
        self.node_id = node_id
        self.node_name = node_name
        self.latitude = latitude
        self.longitude = longitude
        self.server_url = server_url
        self.sample_rate = sample_rate
        
        self.audio_capture = AudioCapture(sample_rate=sample_rate)
        self.mic_array = MicrophoneArray(num_mics=4, spacing_meters=0.1, sample_rate=sample_rate)
        self.classifier = NoiseClassifier(model_type='yamnet', sample_rate=sample_rate)
        
        self.is_running = False
        self.process_thread = None
        
        self.stats = {
            'total_events': 0,
            'by_type': {},
            'avg_db': 0.0,
            'last_event': None
        }
        
    def start(self):
        print(f"Starting Edge Node: {self.node_id} ({self.node_name})")
        print(f"Location: ({self.latitude}, {self.longitude})")
        print(f"Server: {self.server_url}")
        
        self.audio_capture.start()
        self.is_running = True
        
        self.process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.process_thread.start()
        
        print("Edge Node started successfully!")
        
    def stop(self):
        print("Stopping Edge Node...")
        self.is_running = False
        
        if self.process_thread:
            self.process_thread.join(timeout=5)
            
        self.audio_capture.stop()
        print("Edge Node stopped.")
        
    def _process_loop(self):
        while self.is_running:
            try:
                audio_data = self.audio_capture.get_audio_chunk(duration_seconds=1.0)
                
                if audio_data is None:
                    time.sleep(0.1)
                    continue
                    
                db_level = self.audio_capture.get_rms_level(audio_data)
                
                if db_level < 45:
                    time.sleep(0.5)
                    continue
                    
                classification = self.classifier.classify(audio_data)
                noise_type = classification['noise_type']
                confidence = classification['confidence']
                
                direction = self._estimate_direction()
                
                event = {
                    'timestamp': datetime.now().isoformat(),
                    'node_id': self.node_id,
                    'node_name': self.node_name,
                    'noise_type': noise_type,
                    'confidence': confidence,
                    'db_level': db_level,
                    'latitude': self.latitude,
                    'longitude': self.longitude,
                    'location_name': self.node_name,
                    'direction': direction,
                    'classification_scores': classification.get('scores', {})
                }
                
                self._update_stats(event)
                self._send_to_server(event)
                
                print(f"[{self.node_id}] {self.classifier.get_noise_name(noise_type)} "
                      f"({db_level:.1f}dB, conf={confidence:.2f})")
                      
                time.sleep(0.5)
                
            except Exception as e:
                print(f"Error in processing loop: {e}")
                time.sleep(1)
                
    def _estimate_direction(self):
        try:
            test_direction = np.random.randint(0, 360)
            signals = self.mic_array.simulate_array_audio(
                source_direction_degrees=test_direction,
                source_distance=15.0,
                base_frequency=np.random.uniform(200, 1000),
                duration=0.5
            )
            
            delays = self.mic_array.calculate_tdoa(signals)
            direction = self.mic_array.estimate_direction(delays)
            
            return round(direction, 1)
            
        except Exception as e:
            print(f"TDOA estimation error: {e}")
            return None
            
    def _update_stats(self, event):
        noise_type = event['noise_type']
        
        self.stats['total_events'] += 1
        self.stats['by_type'][noise_type] = self.stats['by_type'].get(noise_type, 0) + 1
        
        total_db = self.stats['avg_db'] * (self.stats['total_events'] - 1) + event['db_level']
        self.stats['avg_db'] = total_db / self.stats['total_events']
        
        self.stats['last_event'] = event
        
    def _send_to_server(self, event):
        try:
            url = f"{self.server_url}/api/noise"
            response = requests.post(url, json=event, timeout=5)
            
            if response.status_code != 200:
                print(f"Failed to send event: HTTP {response.status_code}")
                
        except requests.exceptions.RequestException as e:
            print(f"Connection error: {e}")
            
    def get_status(self):
        return {
            'node_id': self.node_id,
            'node_name': self.node_name,
            'location': {
                'latitude': self.latitude,
                'longitude': self.longitude
            },
            'is_running': self.is_running,
            'stats': self.stats.copy()
        }


def create_simulated_nodes(server_url='http://localhost:5000'):
    nodes = [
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
    
    edge_nodes = []
    for node_info in nodes:
        edge_node = EdgeNode(
            node_id=node_info['id'],
            node_name=node_info['name'],
            latitude=node_info['lat'],
            longitude=node_info['lon'],
            server_url=server_url
        )
        edge_nodes.append(edge_node)
        
    return edge_nodes


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Edge Noise Monitoring Node')
    parser.add_argument('--node-id', type=str, default='node_001', help='Node ID')
    parser.add_argument('--node-name', type=str, default='测试节点', help='Node name')
    parser.add_argument('--lat', type=float, default=31.230416, help='Latitude')
    parser.add_argument('--lon', type=float, default=121.473701, help='Longitude')
    parser.add_argument('--server', type=str, default='http://localhost:5000', help='Server URL')
    parser.add_argument('--simulate-all', action='store_true', help='Run all simulated nodes')
    
    args = parser.parse_args()
    
    if args.simulate_all:
        print("Starting all simulated nodes...")
        nodes = create_simulated_nodes(args.server)
        
        for node in nodes:
            node.start()
            
        print("\nAll nodes running. Press Ctrl+C to stop.")
        
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping all nodes...")
            for node in nodes:
                node.stop()
    else:
        node = EdgeNode(
            node_id=args.node_id,
            node_name=args.node_name,
            latitude=args.lat,
            longitude=args.lon,
            server_url=args.server
        )
        
        node.start()
        
        print("\nNode running. Press Ctrl+C to stop.")
        
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            node.stop()
