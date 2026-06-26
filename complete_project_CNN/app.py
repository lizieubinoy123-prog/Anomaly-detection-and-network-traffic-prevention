import os
import sys
# Force UTF-8 output so Unicode characters (✓ etc.) don't crash on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from api import create_app
from api.services.predictor import predictor_service
from pathlib import Path

app, socketio = create_app()
from api.services.capture_service import BackgroundCaptureService
capture_service = BackgroundCaptureService(socketio)
capture_service.start()

if __name__ == '__main__':
    print("="*60)
    print("CICIDS2017 MODULAR INTRUSION DETECTION API + WebSockets")
    print("="*60)
    
    if Path('./artifacts').exists():
        print("Found artifacts directory. Auto-initializing model...")
        if predictor_service.load_artifacts():
            print("[OK] Model initialized successfully!")
    
    print("\nStarting Flask-SocketIO server locally on port 5002...")
    socketio.run(app, debug=True, host='0.0.0.0', port=5002, use_reloader=False)

