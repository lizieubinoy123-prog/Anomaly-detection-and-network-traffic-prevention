# Anomaly-detection-and-network-traffic-prevention
## CICIDS2017 Intrusion Detection System

## Model Information
- **Architecture**: Enhanced CNN + Isolation Forest Anomaly Detection
- **Dataset**: CICIDS2017
- **Framework**: TensorFlow 2.13.0
- **Training Date**: 2026-01-01 19:39:32

## Performance Summary
- **CNN Accuracy**: 0.8879
- **IDS Accuracy**: 0.8878
- **CNN F1-Score**: 0.8864
- **Unknown Attacks Detected**: 286

## Model Classes
- 0: Benign
- 1: Bot
- 2: DDoS
- 3: DoS GoldenEye
- 4: DoS Hulk
- 5: DoS Slowhttptest
- 6: DoS slowloris
- 7: FTP-Patator
- 8: Heartbleed
- 9: Infiltration
- 10: PortScan
- 11: SSH-Patator
- 12: Web Attack Brute Force
- 13: Web Attack Sql Injection
- 14: Web Attack XSS
- 15: UNKNOWN_ATTACK (anomaly detection)

---

## Project Structure

```
complete_project_CNN/
├── api/                  # Modular backend API
│   ├── routes/           # API endpoints
│   ├── services/         # Backend services
│   └── __init__.py
├── artifacts/            # Pre-trained model artifacts
│   ├── final_cnn_ids_model.h5
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   ├── anomaly_detector.pkl
│   └── model_metadata.json
├── artifacts1/           # Additional artifacts & training logs
│   ├── training_history.csv
│   ├── cnn_confusion_matrix.png
│   └── cnn_vs_ids_comparison.png
├── core/                 # Core ML model implementation
│   ├── model_builder.py
│   ├── data_loader.py
│   ├── preprocessor.py
│   ├── train.py
│   └── evaluate.py
├── dashboard/            # React + Vite frontend
│   ├── src/
│   ├── package.json
│   └── vite.config.js
├── app.py                # Modular backend server (with WebSockets)
├── complete_flask_backend.py # All-in-one backend (simple)
├── docker-compose.yml    # Docker compose setup
├── Dockerfile            # Backend Docker file
└── requirements.txt      # Python dependencies
```

---

## Getting Started

### 1. Prerequisites
- **Python 3.10+**
- **Node.js 18+ & npm**

### 2. Setup the Backend

#### Step 1: Install Python dependencies
```bash
cd complete_project_CNN
pip install -r requirements.txt
```

#### Step 2: Run the backend server
Choose one of:

Option A: All-in-one backend (simple, recommended for testing)
```bash
python complete_flask_backend.py
```
Runs on http://localhost:5000

Option B: Modular backend with WebSockets
```bash
python app.py
```
Runs on http://localhost:5002

### 3. Setup the Frontend

#### Step 1: Install Node dependencies
```bash
cd dashboard
npm install
```

#### Step 2: Run the frontend server
```bash
npm run dev
```
Runs on http://localhost:5173

---

## API Endpoints (All-in-one Backend)

| Method | Endpoint          | Description                                |
|--------|-------------------|--------------------------------------------|
| GET    | /                 | API info & status                          |
| POST   | /init             | Initialize the ML model                    |
| POST   | /predict          | Predict threat from packet data            |
| GET    | /health           | Health check                               |
| GET    | /model-info       | Detailed model info                        |
| GET    | /blocklist        | View blocked IP addresses                  |
| POST   | /block-ip         | Block an IP manually                       |
| POST   | /unblock-ip       | Unblock an IP address                      |
| POST   | /generate-packet  | Generate a synthetic network packet        |
| POST   | /init-generator   | Initialize packet generator                |

---

## Technologies Used

### Backend
- Flask, Flask-CORS
- TensorFlow/Keras (CNN + BiLSTM + Attention)
- Scikit-learn (Isolation Forest)
- Pandas, NumPy, Pickle
- Eventlet (WebSockets in modular backend)

### Frontend
- React 19
- Vite
- Tailwind CSS
- Lucide Icons
- Recharts (visualizations)
- Socket.io-client

---

## Usage in Production

```python
import tensorflow as tf
import pickle
import json
import numpy as np

# Load model and artifacts
model = tf.keras.models.load_model('artifacts/final_cnn_ids_model.h5')
with open('artifacts/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('artifacts/label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)
with open('artifacts/anomaly_detector.pkl', 'rb') as f:
    anomaly_detector = pickle.load(f)
with open('artifacts/model_metadata.json', 'r') as f:
    metadata = json.load(f)

# Extract feature vector (ensure correct order from metadata)
selected_features = metadata['feature_info']['selected_features']
```

## Integration Notes
- Ensure input features match the exact order in `selected_features`
- Scale input features using the saved scaler
- Reshape for CNN: (n_samples, n_features, 1)
- Use anomaly detector for benign traffic validation
- Check `benign_class_idx` in metadata for anomaly detection logic
