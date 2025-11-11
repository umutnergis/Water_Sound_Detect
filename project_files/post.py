import requests
import json

# API endpoint
url = "https://www.waguse.com/api.php?action=ekle"

# Headers
headers = {
    "Content-Type": "application/json"
}

# Data payload
data = {
    "username": "admin",
    "password": "admin",
    "sensor_id": 2,
    "veri_tipi": "su",
    "veri_degeri": "fazla akış",
    "isik_suresi": 0
}

try:
    # POST isteği gönder
    response = requests.post(url, headers=headers, json=data)
    
    # Yanıtı kontrol et
    if response.status_code == 200:
        print("İstek başarılı!")
        print("Yanıt:", response.text)
    else:
        print(f"Hata! Status kodu: {response.status_code}")
        print("Yanıt:", response.text)
        
except requests.exceptions.RequestException as e:
    print(f"İstek gönderilirken hata oluştu: {e}")