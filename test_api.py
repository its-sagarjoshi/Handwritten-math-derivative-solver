import requests
import json

url = 'http://127.0.0.1:5000/predict'
try:
    with open('symbol_strip.png', 'rb') as f:
        files = {'image': f}
        r = requests.post(url, files=files)
        print(f"Status Code: {r.status_code}")
        print(json.dumps(r.json(), indent=2))
except Exception as e:
    print(f"Error: {e}")
