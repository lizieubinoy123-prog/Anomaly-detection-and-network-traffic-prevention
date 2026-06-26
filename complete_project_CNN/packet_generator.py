"""
CICIDS2017 Enhanced Network Packet Generator
- Loads real packets from dataset
- Excludes DoS/DDoS attacks
- Mixes dataset (70%) + synthetic (30%) packets
- Compatible with CNN backend
"""

import random
import numpy as np
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class CICIDS2017PacketGenerator:
    """Generate realistic network packets with dataset support"""
    
    def __init__(self, dataset_path=None):
        self.protocols = ['TCP', 'UDP', 'ICMP']
        
        # Attack type distribution (NO DoS/DDoS)
        self.attack_weights = {
            'benign': 0.50,        # 50% benign traffic
            'webattack': 0.15,     # 15% web attacks
            'portscan': 0.15,      # 15% port scans
            'ftppatator': 0.08,    # 8% FTP brute force
            'sshpatator': 0.08,    # 8% SSH brute force
            'bot': 0.02,           # 2% botnet
            'infiltration': 0.02   # 2% infiltration
        }
        
        # Storage for real dataset packets
        self.dataset_packets = {
            'benign': [],
            'webattack': [],
            'portscan': [],
            'ftppatator': [],
            'sshpatator': [],
            'bot': [],
            'infiltration': []
        }
        
        self.dataset_loaded = False
        
        # Load dataset if provided
        if dataset_path:
            self._load_dataset(dataset_path)
    
    def _load_dataset(self, dataset_path):
        """Load and filter dataset - exclude DoS/DDoS attacks"""
        print(f"Loading dataset from {dataset_path}...")
        
        try:
            # Load dataset
            df = pd.read_csv(dataset_path)
            print(f"  Dataset shape: {df.shape}")
            
            # Find label column
            label_col = None
            for col in df.columns:
                if 'label' in col.lower() or col.strip() == 'Label':
                    label_col = col
                    break
            
            if label_col is None:
                print("  ⚠ Warning: Could not find label column, using last column")
                label_col = df.columns[-1]
            
            print(f"  Using label column: '{label_col}'")
            
            # Label mapping (excluding DoS/DDoS)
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
            
            # DoS/DDoS keywords to exclude
            dos_keywords = ['DoS', 'DDoS', 'Slowloris', 'Hulk', 'GoldenEye', 
                           'Heartbleed', 'slowhttptest', 'Slowhttptest']
            
            # Feature columns (all except label and IPs)
            feature_cols = [col for col in df.columns 
                          if col != label_col 
                          and 'ip' not in col.lower() 
                          and 'timestamp' not in col.lower()
                          and 'flow' not in col.lower()[:4]]
            
            # Process each row
            total_rows = len(df)
            processed = 0
            skipped_dos = 0
            
            print(f"  Processing {total_rows} rows...")
            
            for idx, row in df.iterrows():
                if idx % 10000 == 0:
                    print(f"    Progress: {idx}/{total_rows} rows")
                
                original_label = str(row[label_col]).strip()
                
                # Skip DoS/DDoS attacks
                if any(keyword.lower() in original_label.lower() for keyword in dos_keywords):
                    skipped_dos += 1
                    continue
                
                # Map to our categories
                mapped_label = label_mapping.get(original_label)
                if mapped_label:
                    # Extract packet features
                    packet_features = {}
                    for col in feature_cols:
                        value = row[col]
                        if pd.notna(value):
                            packet_features[col.strip().lower().replace(' ', '_')] = float(value)
                    
                    if packet_features:
                        self.dataset_packets[mapped_label].append(packet_features)
                        processed += 1
            
            print(f"\n✓ Dataset loaded successfully!")
            print(f"  Total processed: {processed}")
            print(f"  Skipped DoS/DDoS: {skipped_dos}")
            print(f"\n  Packets by attack type:")
            for attack_type, packets in self.dataset_packets.items():
                if packets:
                    print(f"    • {attack_type}: {len(packets)} packets")
            
            self.dataset_loaded = len([p for p in self.dataset_packets.values() if p]) > 0
            
        except Exception as e:
            print(f"  ✗ Error loading dataset: {e}")
            print(f"  Will use synthetic generation only")
            self.dataset_loaded = False
    
    def generate_ip(self, local=True):
        """Generate IP address"""
        if local:
            return f"192.168.{random.randint(1, 254)}.{random.randint(1, 254)}"
        else:
            return f"{random.randint(1, 223)}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}"
    
    def select_attack_type(self):
        """Select attack type based on weighted distribution"""
        attacks = list(self.attack_weights.keys())
        weights = list(self.attack_weights.values())
        return random.choices(attacks, weights=weights, k=1)[0]
    
    def _use_dataset_packet(self, attack_type, dataset_probability=0.7):
        """Decide whether to use dataset packet (70% chance)"""
        if not self.dataset_loaded:
            return None
        
        if random.random() < dataset_probability:
            packets = self.dataset_packets.get(attack_type, [])
            if packets:
                return random.choice(packets)
        
        return None
    
    def _merge_with_defaults(self, dataset_packet, default_packet):
        """Merge dataset packet with default values"""
        merged = default_packet.copy()
        if dataset_packet:
            merged.update(dataset_packet)
        return merged
    
    def generate_benign_traffic(self, dataset_probability=0.7):
        """Generate normal benign traffic"""
        # Try to get from dataset (70% chance)
        dataset_packet = self._use_dataset_packet('benign', dataset_probability)
        
        # Default synthetic packet
        default_packet = {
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
        
        return self._merge_with_defaults(dataset_packet, default_packet)
    
    def generate_web_attack(self, dataset_probability=0.7):
        """Generate web attack traffic"""
        dataset_packet = self._use_dataset_packet('webattack', dataset_probability)
        
        base = self.generate_benign_traffic(dataset_probability=0)
        base.update({
            'protocol': 'TCP',
            'fwd_packets': random.randint(50, 300),
            'bwd_packets': random.randint(30, 150),
            'fwd_packet_len_total': random.randint(10000, 50000),
            'bwd_packet_len_total': random.randint(5000, 25000),
            'fwd_len_mean': random.uniform(500, 1500),
            'fwd_len_max': random.randint(1000, 1500),
            'fwd_len_std': random.uniform(200, 600),
            'fwd_psh_flags': random.randint(10, 50),
            'bwd_psh_flags': random.randint(5, 30),
            'psh_flag_count': random.randint(15, 80),
            'flow_packets_per_sec': random.uniform(50, 300),
            'fwd_packets_per_sec': random.uniform(30, 200),
            'flow_iat_mean': random.uniform(10, 500),
            'flow_iat_std': random.uniform(5, 200),
            'fwd_iat_mean': random.uniform(10, 300),
            'fwd_iat_std': random.uniform(5, 150),
            'ack_flag_count': random.randint(50, 300),
            'flow_bytes_per_sec': random.uniform(10000, 100000),
            'avg_fwd_seg_size': random.uniform(500, 1400),
            'avg_packet_size': random.uniform(500, 1200),
            'active_mean': random.uniform(5000, 20000),
            'active_std': random.uniform(2000, 8000),
            'active_max': random.uniform(10000, 50000)
        })
        
        return self._merge_with_defaults(dataset_packet, base)
    
    def generate_port_scan(self, dataset_probability=0.7):
        """Generate port scan traffic"""
        dataset_packet = self._use_dataset_packet('portscan', dataset_probability)
        
        base = self.generate_benign_traffic(dataset_probability=0)
        base.update({
            'protocol': 'TCP',
            'flow_duration': random.uniform(100, 5000),
            'fwd_packets': random.randint(1, 5),
            'bwd_packets': random.randint(0, 2),
            'fwd_packet_len_total': random.randint(40, 300),
            'bwd_packet_len_total': random.randint(0, 100),
            'fwd_len_mean': random.uniform(40, 100),
            'avg_packet_size': random.uniform(40, 100),
            'syn_flag_count': random.randint(5, 50),
            'rst_flag_count': random.randint(3, 40),
            'ack_flag_count': random.randint(0, 5),
            'fwd_psh_flags': 0,
            'bwd_psh_flags': 0,
            'psh_flag_count': 0,
            'flow_iat_mean': random.uniform(1, 100),
            'flow_iat_std': random.uniform(0.5, 50),
            'fwd_iat_mean': random.uniform(1, 80),
            'flow_packets_per_sec': random.uniform(50, 500),
            'fwd_packets_per_sec': random.uniform(40, 400),
            'init_win_bytes_fwd': random.randint(1024, 8192),
            'init_win_bytes_bwd': 0
        })
        
        return self._merge_with_defaults(dataset_packet, base)
    
    def generate_ftp_patator(self, dataset_probability=0.7):
        """Generate FTP brute force attack"""
        dataset_packet = self._use_dataset_packet('ftppatator', dataset_probability)
        
        base = self.generate_benign_traffic(dataset_probability=0)
        base.update({
            'protocol': 'TCP',
            'fwd_packets': random.randint(100, 500),
            'bwd_packets': random.randint(50, 300),
            'flow_iat_mean': random.uniform(10, 200),
            'fwd_iat_mean': random.uniform(10, 150),
            'flow_iat_std': random.uniform(5, 100),
            'syn_flag_count': random.randint(20, 100),
            'ack_flag_count': random.randint(100, 500),
            'flow_packets_per_sec': random.uniform(100, 500),
            'fwd_packets_per_sec': random.uniform(80, 400),
            'fwd_len_mean': random.uniform(100, 400),
            'avg_packet_size': random.uniform(100, 500),
            'fwd_psh_flags': random.randint(20, 100),
            'psh_flag_count': random.randint(30, 150),
            'flow_bytes_per_sec': random.uniform(5000, 50000),
            'flow_duration': random.uniform(10000, 100000)
        })
        
        return self._merge_with_defaults(dataset_packet, base)
    
    def generate_ssh_patator(self, dataset_probability=0.7):
        """Generate SSH brute force attack"""
        dataset_packet = self._use_dataset_packet('sshpatator', dataset_probability)
        
        base = self.generate_ftp_patator(dataset_probability=0)
        base.update({
            'fwd_len_mean': random.uniform(200, 600),
            'bwd_len_mean': random.uniform(150, 500),
            'avg_packet_size': random.uniform(200, 700),
            'fwd_len_std': random.uniform(50, 150),
            'packet_len_std': random.uniform(50, 200),
            'syn_flag_count': random.randint(15, 80),
            'ack_flag_count': random.randint(80, 400)
        })
        
        return self._merge_with_defaults(dataset_packet, base)
    
    def generate_bot_traffic(self, dataset_probability=0.7):
        """Generate botnet traffic"""
        dataset_packet = self._use_dataset_packet('bot', dataset_probability)
        
        base = self.generate_benign_traffic(dataset_probability=0)
        base.update({
            'flow_duration': random.uniform(50000, 500000),
            'fwd_packets': random.randint(100, 1000),
            'bwd_packets': random.randint(80, 800),
            'flow_iat_mean': random.uniform(1000, 5000),
            'flow_iat_std': random.uniform(100, 1000),
            'fwd_iat_mean': random.uniform(1000, 4000),
            'fin_flag_count': random.randint(0, 1),
            'ack_flag_count': random.randint(100, 1000),
            'flow_packets_per_sec': random.uniform(10, 50),
            'flow_bytes_per_sec': random.uniform(2000, 20000),
            'active_mean': random.uniform(10000, 50000),
            'active_std': random.uniform(2000, 10000),
            'active_max': random.uniform(20000, 100000),
            'idle_mean': random.uniform(100, 2000),
            'idle_std': random.uniform(50, 1000)
        })
        
        return self._merge_with_defaults(dataset_packet, base)
    
    def generate_infiltration(self, dataset_probability=0.7):
        """Generate infiltration traffic"""
        dataset_packet = self._use_dataset_packet('infiltration', dataset_probability)
        
        base = self.generate_benign_traffic(dataset_probability=0)
        base.update({
            'flow_duration': random.uniform(100000, 1000000),
            'flow_packets_per_sec': random.uniform(1, 10),
            'fwd_packets_per_sec': random.uniform(0.5, 8),
            'flow_iat_mean': random.uniform(5000, 50000),
            'flow_iat_std': random.uniform(3000, 30000),
            'flow_iat_max': random.uniform(50000, 200000),
            'fwd_len_mean': random.uniform(300, 900),
            'fwd_len_std': random.uniform(100, 400),
            'active_mean': random.uniform(10000, 100000),
            'active_std': random.uniform(5000, 50000),
            'active_max': random.uniform(50000, 300000),
            'idle_mean': random.uniform(5000, 50000),
            'idle_std': random.uniform(2000, 30000),
            'idle_max': random.uniform(20000, 150000),
            'syn_flag_count': random.randint(1, 5),
            'ack_flag_count': random.randint(20, 200)
        })
        
        return self._merge_with_defaults(dataset_packet, base)
    
    def generate_packet(self, attack_type=None, dataset_probability=0.7):
        """Generate a packet of specified type or random"""
        if attack_type is None:
            attack_type = self.select_attack_type()
        
        generators = {
            'benign': self.generate_benign_traffic,
            'webattack': self.generate_web_attack,
            'portscan': self.generate_port_scan,
            'ftppatator': self.generate_ftp_patator,
            'sshpatator': self.generate_ssh_patator,
            'bot': self.generate_bot_traffic,
            'infiltration': self.generate_infiltration
        }
        
        generator = generators.get(attack_type, self.generate_benign_traffic)
        packet = generator(dataset_probability)
        packet['attack_type'] = attack_type
        packet['timestamp'] = datetime.now().isoformat()
        packet['source'] = 'dataset' if self.dataset_loaded and random.random() < dataset_probability else 'synthetic'
        
        return packet


# Test the generator
if __name__ == "__main__":
    print("="*70)
    print("ENHANCED CICIDS2017 PACKET GENERATOR TEST")
    print("="*70)
    
    # Test without dataset
    print("\n1. Testing WITHOUT dataset (synthetic only)...")
    generator = CICIDS2017PacketGenerator()
    
    for attack_type in ['benign', 'webattack', 'portscan', 'ftppatator']:
        packet = generator.generate_packet(attack_type)
        print(f"\n{attack_type.upper()}:")
        print(f"  Source: {packet.get('source', 'unknown')}")
        print(f"  Src IP: {packet['src_ip']}")
        print(f"  Fwd Packets: {packet['fwd_packets']}")
        print(f"  Flow Packets/s: {packet['flow_packets_per_sec']:.2f}")
    
    # Test with dataset (if available)
    print("\n" + "="*70)
    print("2. Testing WITH dataset (if available)...")
    print("   Update path below to test dataset loading:")
    print("   generator = CICIDS2017PacketGenerator('path/to/CICIDS2017.csv')")
    
    # Uncomment and update path to test:
    # generator_with_data = CICIDS2017PacketGenerator('/path/to/CICIDS2017.csv')
    # packet = generator_with_data.generate_packet('webattack')
    # print(f"\nPacket source: {packet['source']}")
    
    print("\n" + "="*70)
    print("✓ Generator test complete!")
    print("\nFeatures:")
    print("  ✓ Synthetic packet generation")
    print("  ✓ Dataset loading (when path provided)")
    print("  ✓ DoS/DDoS exclusion")
    print("  ✓ 70/30 dataset/synthetic mix")
    print("  ✓ Compatible with CNN backend")
    print("="*70)