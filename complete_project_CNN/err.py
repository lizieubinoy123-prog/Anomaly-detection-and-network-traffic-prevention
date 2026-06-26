import sys
sys.path.insert(0, '.')
try:
    from api.services.capture_service import CaptureService
    cs = CaptureService()
    print("SUCCESS")
except Exception as e:
    import traceback
    with open('full_err.txt', 'w') as f:
        traceback.print_exc(file=f)
