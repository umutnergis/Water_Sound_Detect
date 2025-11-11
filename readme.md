# Su Sesi Tespit Projesi

## Genel Bakış
Bu proje, makine öğrenimi modelleri kullanarak su seslerini tespit etmek için tasarlanmıştır. Ses verilerini işler ve sesin suyla ilgili bir aktiviteye ait olup olmadığını tahmin eder.

## Proje Yapısı

### `project_files/`
- **aaaa.py**: Yer tutucu script.
- **best_efficientnet_lite0.pth**: Önceden eğitilmiş model dosyası.
- **get.py**: Veri alma scripti.
- **make_mels.py**: Ses verilerini mel spektrogramlarına dönüştürür.
- **post.py**: Son işlem scripti.
- **predict.py**: Model kullanarak tahmin yapar.
- **run_with_post.py**: Son işlemle birlikte tüm süreci çalıştırır.
- **run.py**: Ana çalıştırma scripti.
- **tmp_segments/**: Geçici ses segmentlerini `.npy` formatında içerir.

### `rpi_files/`
- **best_efficientnet_lite0.pth**: Raspberry Pi için önceden eğitilmiş model dosyası.
- **make_mels.py**: Raspberry Pi için ses verilerini mel spektrogramlarına dönüştürür.
- **predict.py**: Raspberry Pi üzerinde tahmin yapar.
- **run_with_post.py**: Raspberry Pi üzerinde son işlemle birlikte tüm süreci çalıştırır.
- **uploaded_code.py**: Raspberry Pi için ek kodlar.

## Nasıl Kullanılır

1. **Ortamı Hazırlayın**:
   - Gerekli Python paketlerini yükleyin.
   - Önceden eğitilmiş model dosyasının doğru dizinde olduğundan emin olun.

2. **Scriptleri Çalıştırın**:
   - Ana çalıştırma için `run.py` dosyasını kullanın.
   - Raspberry Pi için `rpi_files/` dizinindeki scriptleri kullanın.

3. **Ses Verilerini İşleyin**:
   - Ses dosyalarını uygun dizine yerleştirin.
   - Mel spektrogramları oluşturmak için `make_mels.py` dosyasını kullanın.

4. **Su Seslerini Tahmin Edin**:
   - Ses segmentlerini sınıflandırmak için `predict.py` dosyasını çalıştırın.

## Gereksinimler
- Python 3.8 veya üzeri
- Gerekli kütüphaneler: `torch`, `numpy`, `librosa`

## Teşekkür
Bu proje, ses sınıflandırması için EfficientNet Lite0 modelini kullanmaktadır.