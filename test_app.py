import urllib.request
import urllib.parse
import json
import io
import time

BASE_URL = "http://127.0.0.1:5000"

def test_endpoint(path, expected_status=200):
    try:
        req = urllib.request.Request(f"{BASE_URL}{path}")
        with urllib.request.urlopen(req) as response:
            if response.status == expected_status:
                print(f"[OK] GET {path}")
                return True
            else:
                print(f"[FAIL] GET {path} - Status: {response.status}")
                return False
    except urllib.error.HTTPError as e:
        print(f"[FAIL] GET {path} - Status: {e.code}")
        return False
    except Exception as e:
        print(f"[ERROR] GET {path} - {e}")
        return False

def test_predict():
    try:
        # Create a dummy image (a valid JPEG)
        from PIL import Image
        img = Image.new('RGB', (256, 256), color = 'gray')
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='JPEG')
        img_data = img_byte_arr.getvalue()
        
        # Build multipart/form-data manually
        boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
        body = bytearray()
        
        # Add form fields
        fields = {
            'patientName': 'Test User',
            'age': '30',
            'gender': 'Male',
            'scan_type': 'Brain MRI'
        }
        for key, val in fields.items():
            body.extend(f"--{boundary}\r\n".encode('utf-8'))
            body.extend(f"Content-Disposition: form-data; name=\"{key}\"\r\n\r\n".encode('utf-8'))
            body.extend(f"{val}\r\n".encode('utf-8'))
            
        # Add file field
        body.extend(f"--{boundary}\r\n".encode('utf-8'))
        body.extend(f"Content-Disposition: form-data; name=\"file\"; filename=\"dummy.jpg\"\r\n".encode('utf-8'))
        body.extend(f"Content-Type: image/jpeg\r\n\r\n".encode('utf-8'))
        body.extend(img_data)
        body.extend(b"\r\n")
        
        # End boundary
        body.extend(f"--{boundary}--\r\n".encode('utf-8'))
        
        req = urllib.request.Request(f"{BASE_URL}/predict", data=body)
        req.add_header('Content-Type', f'multipart/form-data; boundary={boundary}')
        
        with urllib.request.urlopen(req) as response:
            if response.status == 200:
                result_data = json.loads(response.read().decode('utf-8'))
                record_id = result_data.get('record_id')
                print(f"[OK] POST /predict - Created Record ID: {record_id}")
                return record_id
            else:
                print(f"[FAIL] POST /predict - Status: {response.status}")
                return None
    except urllib.error.HTTPError as e:
        print(f"[FAIL] POST /predict - Status: {e.code}, Body: {e.read().decode()}")
        return None
    except Exception as e:
        print(f"[ERROR] POST /predict - {e}")
        return None

if __name__ == "__main__":
    print("Running Tests on all sections...\n")
    
    endpoints = [
        "/",
        "/history",
        "/analytics",
        "/about",
        "/contact"
    ]
    
    for ep in endpoints:
        test_endpoint(ep)
        time.sleep(0.5)
        
    print("\nTesting AI Prediction Pipeline...")
    record_id = test_predict()
    
    if record_id:
        print(f"\nTesting Result Page for Record ID: {record_id}...")
        test_endpoint(f"/result/{record_id}")
        print(f"Testing PDF Download for Record ID: {record_id}...")
        test_endpoint(f"/download_report/{record_id}")
    
    print("\nTests Completed.")
