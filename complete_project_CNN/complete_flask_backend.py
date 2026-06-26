from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle
import json
import logging
from datetime import datetime
import warnings
from pathlib import Path
import random

warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Path to store blocked IPs
BLOCKLIST_PATH = Path("./artifacts/blocked_ips.json")

def get_blocked_ips():
    """Load blocked IPs from file"""
    if BLOCKLIST_PATH.exists():
        with open(BLOCKLIST_PATH, "r") as f:
            return set(json.load(f))
    return set()

def save_blocked_ips(ip_set):
    """Save blocked IPs to file"""
    BLOCKLIST_PATH.parent.mkdir(exist_ok=True)
    with open(BLOCKLIST_PATH, "w") as f:
        json.dump(list(ip_set), f, indent=2)

@app.before_request
def check_blocklist():
    """Check if IP is blocked before processing request"""
    if request.endpoint in ['get_blocklist', 'block_ip', 'unblock_ip']:
        return None
    
    blocked = get_blocked_ips()
    client_ip = request.remote_addr
    
    if client_ip in blocked:
        logger.warning(f"Blocked IP attempted access: {client_ip}")
        return jsonify({
            "error": "Access Denied",
            "message": "Your IP address has been blocked",
            "ip": client_ip
        }), 403

# ============================================================================
# INTEGRATED PACKET GENERATOR
# ============================================================================

class CICIDS2017PacketGenerator:
    """Generate realistic network packets with dataset support"""
    
    def __init__(self, dataset_path=None):
        self.protocols = ['TCP', 'UDP', 'ICMP']
        
        # Attack type distribution (NO DoS/DDoS)
        self.attack_weights = {
            'benign': 0.50,
            'webattack': 0.15,
            'portscan': 0.15,
            'ftppatator': 0.08,
            'sshpatator': 0.08,
            'bot': 0.02,
            'infiltration': 0.02
        }
        
        self.dataset_packets = {
            'benign': [], 'webattack': [], 'portscan': [],
            'ftppatator': [], 'sshpatator': [], 'bot': [], 'infiltration': []
        }
        
        self.dataset_loaded = False
        
        if dataset_path:
            self._load_dataset(dataset_path)
    
    def _load_dataset(self, dataset_path):
        """Load and filter dataset - exclude DoS/DDoS attacks"""
        logger.info(f"Loading dataset from {dataset_path}...")
        
        try:
            df = pd.read_csv(dataset_path)
            logger.info(f"Dataset shape: {df.shape}")
            
            label_col = None
            for col in df.columns:
                if 'label' in col.lower() or col.strip() == 'Label':
                    label_col = col
                    break
            
            if label_col is None:
                label_col = df.columns[-1]
            
            label_mapping = {
                'BENIGN': 'benign',
                'PortScan': 'portscan',
                'FTP-Patator': 'ftppatator',
                'SSH-Patator': 'sshpatator',
                'Bot': 'bot',
                'Infiltration': 'infiltration',
                'Web Attack – Brute Force': 'webattack',
                'Web Attack – XSS': 'webattack',
                'Web Attack – Sql Injection': 'webattack',
            }
            
            dos_keywords = ['DoS', 'DDoS', 'Slowloris', 'Hulk', 'GoldenEye', 
                           'Heartbleed', 'slowhttptest', 'Slowhttptest']
            
            feature_cols = [col for col in df.columns 
                          if col != label_col 
                          and 'ip' not in col.lower() 
                          and 'timestamp' not in col.lower()
                          and 'flow' not in col.lower()[:4]]
            
            processed = 0
            skipped_dos = 0
            
            for idx, row in df.iterrows():
                if idx % 10000 == 0:
                    logger.info(f"Processing: {idx}/{len(df)} rows")
                
                original_label = str(row[label_col]).strip()
                
                if any(keyword.lower() in original_label.lower() for keyword in dos_keywords):
                    skipped_dos += 1
                    continue
                
                mapped_label = label_mapping.get(original_label)
                if mapped_label:
                    packet_features = {}
                    for col in feature_cols:
                        value = row[col]
                        if pd.notna(value):
                            packet_features[col.strip().lower().replace(' ', '_')] = float(value)
                    
                    if packet_features:
                        self.dataset_packets[mapped_label].append(packet_features)
                        processed += 1
            
            logger.info(f"Dataset loaded! Processed: {processed}, Skipped DoS/DDoS: {skipped_dos}")
            for attack_type, packets in self.dataset_packets.items():
                if packets:
                    logger.info(f"  {attack_type}: {len(packets)} packets")
            
            self.dataset_loaded = len([p for p in self.dataset_packets.values() if p]) > 0
            
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            self.dataset_loaded = False
    
    def generate_ip(self, local=True):
        if local:
            return f"192.168.{random.randint(1, 254)}.{random.randint(1, 254)}"
        return f"{random.randint(1, 223)}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}"
    
    def select_attack_type(self):
        attacks = list(self.attack_weights.keys())
        weights = list(self.attack_weights.values())
        return random.choices(attacks, weights=weights, k=1)[0]
    
    def _use_dataset_packet(self, attack_type, dataset_probability=0.7):
        if not self.dataset_loaded:
            return None
        
        if random.random() < dataset_probability:
            packets = self.dataset_packets.get(attack_type, [])
            if packets:
                return random.choice(packets)
        return None
    
    def _merge_with_defaults(self, dataset_packet, default_packet):
        merged = default_packet.copy()
        if dataset_packet:
            merged.update(dataset_packet)
        return merged
    
    def _get_base_packet(self):
        """Generate base packet with all required features"""
        return {
            'src_ip': self.generate_ip(True),
            'dst_ip': self.generate_ip(False),
            'protocol': random.choice(['TCP', 'TCP', 'UDP']),
            'flow_duration': random.uniform(1000, 50000),
            'fwd_packets': random.randint(3, 20),
            'bwd_packets': random.randint(2, 15),
            'fwd_packet_len_total': random.randint(500, 5000),
            'bwd_packet_len_total': random.randint(300, 3000),
            'fwd_len_max': random.randint(100, 1500),
            'fwd_len_min': random.randint(40, 100),
            'fwd_len_mean': random.uniform(100, 800),
            'fwd_len_std': random.uniform(50, 300),
            'bwd_len_max': random.randint(80, 1200),
            'bwd_len_min': random.randint(40, 80),
            'bwd_len_mean': random.uniform(80, 600),
            'bwd_len_std': random.uniform(40, 250),
            'flow_bytes_per_sec': random.uniform(500, 5000),
            'flow_packets_per_sec': random.uniform(5, 50),
            'flow_iat_mean': random.uniform(500, 5000),
            'flow_iat_std': random.uniform(200, 2000),
            'flow_iat_max': random.uniform(1000, 10000),
            'flow_iat_min': random.uniform(10, 500),
            'fwd_iat_total': random.uniform(2000, 20000),
            'fwd_iat_mean': random.uniform(500, 3000),
            'fwd_iat_std': random.uniform(200, 1500),
            'fwd_iat_max': random.uniform(1000, 8000),
            'fwd_iat_min': random.uniform(10, 300),
            'bwd_iat_total': random.uniform(1500, 15000),
            'bwd_iat_mean': random.uniform(400, 2500),
            'bwd_iat_std': random.uniform(150, 1200),
            'bwd_iat_max': random.uniform(800, 6000),
            'bwd_iat_min': random.uniform(10, 250),
            'fwd_psh_flags': random.randint(0, 3),
            'bwd_psh_flags': random.randint(0, 3),
            'fwd_urg_flags': 0,
            'bwd_urg_flags': 0,
            'fwd_header_len': 20,
            'bwd_header_len': 20,
            'fwd_packets_per_sec': random.uniform(3, 30),
            'bwd_packets_per_sec': random.uniform(2, 20),
            'min_packet_len': 40,
            'max_packet_len': random.randint(1000, 1500),
            'packet_len_mean': random.uniform(300, 800),
            'packet_len_std': random.uniform(100, 400),
            'packet_len_var': random.uniform(10000, 160000),
            'fin_flag_count': random.randint(0, 2),
            'syn_flag_count': 1,
            'rst_flag_count': 0,
            'psh_flag_count': random.randint(0, 5),
            'ack_flag_count': random.randint(5, 20),
            'urg_flag_count': 0,
            'cwe_flag_count': 0,
            'ece_flag_count': 0,
            'down_up_ratio': random.uniform(0.5, 2.0),
            'avg_packet_size': random.uniform(300, 800),
            'avg_fwd_seg_size': random.uniform(200, 700),
            'avg_bwd_seg_size': random.uniform(150, 500),
            'subflow_fwd_packets': random.randint(3, 15),
            'subflow_fwd_bytes': random.randint(500, 4000),
            'subflow_bwd_packets': random.randint(2, 10),
            'subflow_bwd_bytes': random.randint(300, 2500),
            'init_win_bytes_fwd': random.randint(4096, 65535),
            'init_win_bytes_bwd': random.randint(4096, 65535),
            'act_data_pkt_fwd': random.randint(2, 8),
            'min_seg_size_fwd': 20,
            'active_mean': random.uniform(0, 5000),
            'active_std': random.uniform(0, 2000),
            'active_max': random.uniform(0, 10000),
            'active_min': 0,
            'idle_mean': random.uniform(0, 3000),
            'idle_std': random.uniform(0, 1500),
            'idle_max': random.uniform(0, 8000),
            'idle_min': 0
        }
    
    def generate_packet(self, attack_type=None, dataset_probability=0.7):
        """Generate a packet of specified type or random"""
        if attack_type is None:
            attack_type = self.select_attack_type()
        
        # Try to get from dataset first
        dataset_packet = self._use_dataset_packet(attack_type, dataset_probability)
        
        # Generate base synthetic packet
        base = self._get_base_packet()
        
        # Apply attack-specific modifications
        if attack_type == 'webattack':
            base.update({
                'protocol': 'TCP',
                'fwd_packets': random.randint(50, 300),
                'bwd_packets': random.randint(30, 150),
                'fwd_psh_flags': random.randint(10, 50),
                'flow_packets_per_sec': random.uniform(50, 300),
            })
        elif attack_type == 'portscan':
            base.update({
                'protocol': 'TCP',
                'fwd_packets': random.randint(1, 5),
                'bwd_packets': random.randint(0, 2),
                'syn_flag_count': random.randint(5, 50),
                'rst_flag_count': random.randint(3, 40),
            })
        elif attack_type == 'ftppatator':
            base.update({
                'protocol': 'TCP',
                'fwd_packets': random.randint(100, 500),
                'flow_packets_per_sec': random.uniform(100, 500),
                'syn_flag_count': random.randint(20, 100),
            })
        elif attack_type == 'sshpatator':
            base.update({
                'protocol': 'TCP',
                'fwd_packets': random.randint(100, 500),
                'fwd_len_mean': random.uniform(200, 600),
            })
        elif attack_type == 'bot':
            base.update({
                'flow_duration': random.uniform(50000, 500000),
                'fwd_packets': random.randint(100, 1000),
                'flow_iat_mean': random.uniform(1000, 5000),
            })
        elif attack_type == 'infiltration':
            base.update({
                'flow_duration': random.uniform(100000, 1000000),
                'flow_packets_per_sec': random.uniform(1, 10),
                'active_mean': random.uniform(10000, 100000),
            })
        
        # Merge with dataset packet if available
        packet = self._merge_with_defaults(dataset_packet, base)
        packet['attack_type'] = attack_type
        packet['timestamp'] = datetime.now().isoformat()
        packet['source'] = 'dataset' if dataset_packet else 'synthetic'
        
        return packet

# ============================================================================
# CICIDS2017 PREDICTOR
# ============================================================================

class CICIDS2017Predictor:
    def __init__(self, artifacts_dir):
        self.artifacts_dir = Path(artifacts_dir)
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.anomaly_detector = None
        self.metadata = None
        self.is_ready = False
        
    def load_artifacts(self):
        try:
            logger.info("Loading CICIDS2017 model artifacts...")
            
            with open(self.artifacts_dir / "model_metadata.json", "r") as f:
                self.metadata = json.load(f)
            
            model_path = self.artifacts_dir / "final_cnn_ids_model.h5"
            if not model_path.exists():
                model_path = self.artifacts_dir / "best_cnn_model.h5"
            
            # Custom SpatialDropout1D that accepts extra args
            class CustomSpatialDropout1D(SpatialDropout1D):
                def __init__(self, *args, **kwargs):
                    # Remove any unexpected kwargs
                    kwargs.pop('trainable', None)
                    kwargs.pop('dtype', None)
                    super().__init__(*args, **kwargs)
            
            # Load model with custom objects
            self.model = tf.keras.models.load_model(
                str(model_path), 
                custom_objects={
                    'SpatialDropout1D': CustomSpatialDropout1D
                }
            )
            
            with open(self.artifacts_dir / "scaler.pkl", "rb") as f:
                self.scaler = pickle.load(f)
            
            with open(self.artifacts_dir / "label_encoder.pkl", "rb") as f:
                self.label_encoder = pickle.load(f)
                
            with open(self.artifacts_dir / "anomaly_detector.pkl", "rb") as f:
                self.anomaly_detector = pickle.load(f)
            
            self.selected_features = self.metadata["feature_info"]["selected_features"]
            self.benign_class_idx = self.metadata["data_info"]["benign_class_idx"]
            self.class_names = self.metadata["class_info"]["class_names"]
            
            logger.info(f"Model supports {len(self.class_names)} attack classes")
            self.is_ready = True
            return True
            
        except Exception as e:
            logger.error(f"Failed to load artifacts: {e}")
            import traceback
            traceback.print_exc()
            self.is_ready = False
            return False
    
    def extract_features_from_packet(self, packet_data):
        try:
            feature_mapping = {
                'Flow Duration': packet_data.get('flow_duration', 1000),
                'Total Fwd Packets': packet_data.get('fwd_packets', 5),
                'Total Backward Packets': packet_data.get('bwd_packets', 3),
                'Fwd Packets Length Total': packet_data.get('fwd_packet_len_total', 1500),
                'Bwd Packets Length Total': packet_data.get('bwd_packet_len_total', 800),
                'Fwd Packet Length Max': packet_data.get('fwd_len_max', 300),
                'Fwd Packet Length Min': packet_data.get('fwd_len_min', 60),
                'Fwd Packet Length Mean': packet_data.get('fwd_len_mean', 200),
                'Fwd Packet Length Std': packet_data.get('fwd_len_std', 50),
                'Bwd Packet Length Max': packet_data.get('bwd_len_max', 200),
                'Bwd Packet Length Min': packet_data.get('bwd_len_min', 40),
                'Bwd Packet Length Mean': packet_data.get('bwd_len_mean', 100),
                'Bwd Packet Length Std': packet_data.get('bwd_len_std', 30),
                'Flow Bytes/s': packet_data.get('flow_bytes_per_sec', 1000),
                'Flow Packets/s': packet_data.get('flow_packets_per_sec', 10),
                'Flow IAT Mean': packet_data.get('flow_iat_mean', 1000),
                'Flow IAT Std': packet_data.get('flow_iat_std', 500),
                'Flow IAT Max': packet_data.get('flow_iat_max', 2000),
                'Flow IAT Min': packet_data.get('flow_iat_min', 100),
                'Fwd IAT Total': packet_data.get('fwd_iat_total', 5000),
                'Fwd IAT Mean': packet_data.get('fwd_iat_mean', 1000),
                'Fwd IAT Std': packet_data.get('fwd_iat_std', 500),
                'Fwd IAT Max': packet_data.get('fwd_iat_max', 2000),
                'Fwd IAT Min': packet_data.get('fwd_iat_min', 100),
                'Bwd IAT Total': packet_data.get('bwd_iat_total', 3000),
                'Bwd IAT Mean': packet_data.get('bwd_iat_mean', 1000),
                'Bwd IAT Std': packet_data.get('bwd_iat_std', 400),
                'Bwd IAT Max': packet_data.get('bwd_iat_max', 1500),
                'Bwd IAT Min': packet_data.get('bwd_iat_min', 50),
                'Fwd PSH Flags': packet_data.get('fwd_psh_flags', 0),
                'Bwd PSH Flags': packet_data.get('bwd_psh_flags', 0),
                'Fwd URG Flags': packet_data.get('fwd_urg_flags', 0),
                'Bwd URG Flags': packet_data.get('bwd_urg_flags', 0),
                'Fwd Header Length': packet_data.get('fwd_header_len', 20),
                'Bwd Header Length': packet_data.get('bwd_header_len', 20),
                'Fwd Packets/s': packet_data.get('fwd_packets_per_sec', 5),
                'Bwd Packets/s': packet_data.get('bwd_packets_per_sec', 3),
                'Min Packet Length': packet_data.get('min_packet_len', 60),
                'Max Packet Length': packet_data.get('max_packet_len', 1500),
                'Packet Length Mean': packet_data.get('packet_len_mean', 500),
                'Packet Length Std': packet_data.get('packet_len_std', 200),
                'Packet Length Variance': packet_data.get('packet_len_var', 40000),
                'FIN Flag Count': packet_data.get('fin_flag_count', 0),
                'SYN Flag Count': packet_data.get('syn_flag_count', 1),
                'RST Flag Count': packet_data.get('rst_flag_count', 0),
                'PSH Flag Count': packet_data.get('psh_flag_count', 0),
                'ACK Flag Count': packet_data.get('ack_flag_count', 1),
                'URG Flag Count': packet_data.get('urg_flag_count', 0),
                'CWE Flag Count': packet_data.get('cwe_flag_count', 0),
                'ECE Flag Count': packet_data.get('ece_flag_count', 0),
                'Down/Up Ratio': packet_data.get('down_up_ratio', 1.0),
                'Average Packet Size': packet_data.get('avg_packet_size', 500),
                'Avg Fwd Segment Size': packet_data.get('avg_fwd_seg_size', 300),
                'Avg Bwd Segment Size': packet_data.get('avg_bwd_seg_size', 200),
                'Subflow Fwd Packets': packet_data.get('subflow_fwd_packets', 5),
                'Subflow Fwd Bytes': packet_data.get('subflow_fwd_bytes', 1500),
                'Subflow Bwd Packets': packet_data.get('subflow_bwd_packets', 3),
                'Subflow Bwd Bytes': packet_data.get('subflow_bwd_bytes', 800),
                'Init_Win_bytes_forward': packet_data.get('init_win_bytes_fwd', 8192),
                'Init_Win_bytes_backward': packet_data.get('init_win_bytes_bwd', 8192),
                'act_data_pkt_fwd': packet_data.get('act_data_pkt_fwd', 3),
                'min_seg_size_forward': packet_data.get('min_seg_size_fwd', 20),
                'Active Mean': packet_data.get('active_mean', 0),
                'Active Std': packet_data.get('active_std', 0),
                'Active Max': packet_data.get('active_max', 0),
                'Active Min': packet_data.get('active_min', 0),
                'Idle Mean': packet_data.get('idle_mean', 0),
                'Idle Std': packet_data.get('idle_std', 0),
                'Idle Max': packet_data.get('idle_max', 0),
                'Idle Min': packet_data.get('idle_min', 0)
            }
            
            feature_values = [float(feature_mapping.get(fn, 0.0)) for fn in self.selected_features]
            return np.array(feature_values)
            
        except Exception as e:
            logger.error(f"Feature extraction error: {e}")
            return np.zeros(len(self.selected_features))
    
    def predict(self, packet_data, confidence_threshold=0.8):
        if not self.is_ready:
            return {'error': 'Model not ready'}
        
        try:
            features = self.extract_features_from_packet(packet_data)
            features_scaled = self.scaler.transform([features])
            features_cnn = features_scaled.reshape(1, len(self.selected_features), 1)
            
            cnn_prediction = self.model.predict(features_cnn, verbose=0)
            predicted_class_idx = int(np.argmax(cnn_prediction[0]))
            cnn_confidence = float(np.max(cnn_prediction[0]))
            
            predicted_class = self.class_names[predicted_class_idx]
            anomaly_detected = False
            
            if predicted_class_idx == self.benign_class_idx and cnn_confidence > confidence_threshold:
                anomaly_score = float(self.anomaly_detector.decision_function(features_scaled)[0])
                is_anomaly = bool(self.anomaly_detector.predict(features_scaled)[0] == -1)
                anomaly_detected = is_anomaly
                
                if is_anomaly:
                    predicted_class = "UNKNOWN_ATTACK"
                    confidence = min(95.0, abs(anomaly_score) * 20 + 70)
                    is_attack = True
                else:
                    confidence = cnn_confidence * 100
                    is_attack = False
            else:
                confidence = cnn_confidence * 100
                is_attack = bool(predicted_class.upper() != 'BENIGN')
            
            threat_type = self.map_to_dashboard_format(predicted_class)
            
            return {
                'predicted_class': str(predicted_class),
                'threat_type': str(threat_type),
                'confidence': round(float(confidence), 1),
                'is_attack': bool(is_attack),
                'cnn_confidence': round(float(cnn_confidence) * 100, 1),
                'anomaly_detected': bool(anomaly_detected),
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return {'error': str(e)}
    
    def map_to_dashboard_format(self, predicted_class):
        mapping = {
            'BENIGN': 'benign',
            'DDoS': 'ddos',
            'DoS Hulk': 'doshulk',
            'DoS GoldenEye': 'dosgoldeneye', 
            'DoS slowloris': 'dosslowloris',
            'DoS Slowhttptest': 'dosslowloris',
            'Heartbleed': 'heartbleed',
            'Web Attack – Brute Force': 'webattack',
            'Web Attack – XSS': 'webattack',
            'Web Attack – Sql Injection': 'webattack',
            'FTP-Patator': 'ftppatator',
            'SSH-Patator': 'sshpatator',
            'PortScan': 'portscan',
            'Bot': 'bot',
            'Infiltration': 'infiltration',
            'UNKNOWN_ATTACK': 'unknown'
        }
        return mapping.get(predicted_class, 'unknown')

# Initialize predictor and packet generator
predictor = CICIDS2017Predictor('./artifacts')
packet_generator = None  # Will be initialized with dataset path if provided

# ============================================================================
# IP BLOCKING ENDPOINTS
# ============================================================================

@app.route('/blocklist', methods=['GET'])
def get_blocklist():
    try:
        blocked = get_blocked_ips()
        return jsonify({
            'status': 'success',
            'blocked_ips': list(blocked),
            'count': len(blocked)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/block-ip', methods=['POST'])
def block_ip():
    try:
        data = request.json
        ip_to_block = data.get('ip')
        reason = data.get('reason', 'Manual block')
        
        if not ip_to_block:
            return jsonify({'error': 'No IP address provided'}), 400
        
        blocked = get_blocked_ips()
        
        if ip_to_block in blocked:
            return jsonify({
                'status': 'info',
                'message': f'IP {ip_to_block} is already blocked'
            }), 200
        
        blocked.add(ip_to_block)
        save_blocked_ips(blocked)
        
        logger.info(f"IP blocked: {ip_to_block} - Reason: {reason}")
        
        return jsonify({
            'status': 'success',
            'message': f'IP {ip_to_block} has been blocked',
            'ip': ip_to_block,
            'reason': reason,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error blocking IP: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/unblock-ip', methods=['POST'])
def unblock_ip():
    try:
        data = request.json
        ip_to_unblock = data.get('ip')
        
        if not ip_to_unblock:
            return jsonify({'error': 'No IP address provided'}), 400
        
        blocked = get_blocked_ips()
        
        if ip_to_unblock not in blocked:
            return jsonify({
                'status': 'info',
                'message': f'IP {ip_to_unblock} is not in the blocklist'
            }), 200
        
        blocked.remove(ip_to_unblock)
        save_blocked_ips(blocked)
        
        logger.info(f"IP unblocked: {ip_to_unblock}")
        
        return jsonify({
            'status': 'success',
            'message': f'IP {ip_to_unblock} has been unblocked',
            'ip': ip_to_unblock,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error unblocking IP: {e}")
        return jsonify({'error': str(e)}), 500

# ============================================================================
# PACKET GENERATOR ENDPOINTS
# ============================================================================

@app.route('/generate-packet', methods=['POST'])
def generate_packet_endpoint():
    """Generate a realistic network packet"""
    global packet_generator
    
    if packet_generator is None:
        return jsonify({'error': 'Packet generator not initialized'}), 400
    
    try:
        data = request.json or {}
        attack_type = data.get('attack_type', None)
        dataset_probability = data.get('dataset_probability', 0.7)
        
        packet = packet_generator.generate_packet(attack_type, dataset_probability)
        return jsonify(packet)
        
    except Exception as e:
        logger.error(f"Packet generation error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/init-generator', methods=['POST'])
def init_generator():
    """Initialize packet generator with optional dataset path"""
    global packet_generator
    
    try:
        data = request.json or {}
        dataset_path = data.get('dataset_path', None)
        
        packet_generator = CICIDS2017PacketGenerator(dataset_path)
        
        return jsonify({
            'status': 'success',
            'message': 'Packet generator initialized',
            'dataset_loaded': packet_generator.dataset_loaded,
            'attack_types': list(packet_generator.attack_weights.keys())
        })
        
    except Exception as e:
        logger.error(f"Generator initialization error: {e}")
        return jsonify({'error': str(e)}), 500

# ============================================================================
# STANDARD ENDPOINTS
# ============================================================================

@app.route('/')
def home():
    return jsonify({
        'message': 'CICIDS2017 CNN-LSTM Intrusion Detection System API',
        'version': '2.0',
        'status': 'ready' if predictor.is_ready else 'loading',
        'packet_generator': 'ready' if packet_generator else 'not initialized',
        'features': ['threat_detection', 'ip_blocking', 'anomaly_detection', 'packet_generation']
    })

@app.route('/init', methods=['POST'])
def initialize_model():
    """Initialize the model with artifacts"""
    try:
        success = predictor.load_artifacts()
        if success:
            return jsonify({
                'status': 'Model initialized successfully',
                'model_info': {
                    'classes': len(predictor.class_names),
                    'features': len(predictor.selected_features),
                    'architecture': 'Enhanced CNN + Isolation Forest'
                }
            })
        else:
            return jsonify({'error': 'Failed to initialize model'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict_threat():
    """Predict threat from network packet data"""
    if not predictor.is_ready:
        return jsonify({'error': 'Model not initialized'}), 400
    
    try:
        packet_data = request.json
        if not packet_data:
            return jsonify({'error': 'No packet data provided'}), 400
        
        result = predictor.predict(packet_data)
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Prediction endpoint error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    blocked = get_blocked_ips()
    return jsonify({
        'status': 'healthy',
        'model_loaded': predictor.is_ready,
        'packet_generator_ready': packet_generator is not None,
        'dataset_loaded': packet_generator.dataset_loaded if packet_generator else False,
        'timestamp': datetime.now().isoformat(),
        'blocked_ips_count': len(blocked),
        'model_info': {
            'classes': len(predictor.class_names) if predictor.is_ready else 0,
            'features': len(predictor.selected_features) if predictor.is_ready else 0
        }
    })

@app.route('/model-info', methods=['GET'])
def model_info():
    """Get detailed model information"""
    if not predictor.is_ready:
        return jsonify({'error': 'Model not ready'}), 400
    
    return jsonify({
        'model_metadata': predictor.metadata,
        'feature_names': predictor.selected_features,
        'class_names': predictor.class_names,
        'benign_class': predictor.class_names[predictor.benign_class_idx]
    })

if __name__ == '__main__':
    print("="*60)
    print("CICIDS2017 INTRUSION DETECTION API v2.0")
    print("="*60)
    
    # Auto-initialize model if artifacts exist
    if Path('./artifacts').exists():
        print("Found artifacts directory. Auto-initializing model...")
        success = predictor.load_artifacts()
        if success:
            print("✓ Model initialized successfully!")
        else:
            print("✗ Model initialization failed. Check artifacts.")
    else:
        print("Artifacts directory not found.")
    
    # Initialize packet generator
    #print("\nInitializing packet generator...")
    # Option 1: Without dataset (synthetic only)
    #packet_generator = CICIDS2017PacketGenerator()
    #print("✓ Packet generator initialized (synthetic mode)")
    
    # Option 2: Uncomment to use dataset
    dataset_path = r"C:\Users\aksha\Documents\projects\project_sapience\IDPS\tes\data\CICIDS2017_sample.csv"  # Update with your path
    packet_generator = CICIDS2017PacketGenerator(dataset_path)
    # print(f"✓ Packet generator initialized with dataset: {packet_generator.dataset_loaded}")
    
    print("\nStarting Flask server...")
    print("API endpoints:")
    print("  GET  /               - API info")
    print("  POST /init           - Initialize model") 
    print("  POST /predict        - Predict threats")
    print("  GET  /health         - Health check")
    print("  GET  /model-info     - Model details")
    print("  GET  /blocklist      - View blocked IPs")
    print("  POST /block-ip       - Block IP manually")
    print("  POST /unblock-ip     - Unblock IP")
    print("  POST /generate-packet - Generate packet")
    print("  POST /init-generator  - Initialize generator")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)