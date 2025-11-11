import requests

# API endpoint
url = "https://www.waguse.com/api.php"

try:
    # GET isteği gönder
    response = requests.get(url)
    
    # Yanıtı kontrol et
    if response.status_code == 200:
        print("İstek başarılı!")
        
        # JSON yanıt kontrolü
        try:
            json_data = response.json()
            print("JSON Yanıt:")
            print(json_data)
        except:
            # JSON değilse metin olarak yazdır
            print("Metin Yanıt:")
            print(response.text)
            
    else:
        print(f"Hata! Status kodu: {response.status_code}")
        print("Yanıt:", response.text)
        
except requests.exceptions.RequestException as e:
    print(f"Bağlantı hatası: {e}")