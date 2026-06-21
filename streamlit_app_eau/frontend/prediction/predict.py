import json
import requests

BACKEND_URL = "http://localhost:8000"

def predict(result):
    header = {'Content-Type': 'application/json'}
    payload = json.dumps(result)
    response = requests.post(f"{BACKEND_URL}/prediction", headers=header, data=payload, timeout=10)
    response.raise_for_status()
    return response.text

def notify_pred(id: str, resp: str):
    response = requests.patch(f"{BACKEND_URL}/prediction/{id}/{resp}", timeout=10)
    response.raise_for_status()
    return response.text