# Görüntü İşleme ile Yaş Tahmini ve Görsel Doğrulama

YZM 320 için Türkçe, yerel bir Streamlit uygulaması. Bir fotoğrafı veya GIF karesini seçip **Analiz Et** düğmesine basın. Dört sonuç sekmesi kopyala-yapıştır bölgelerini, iki yapay üretim modelinin skorlarını, özgün dosyanın etiketlerini ve kişi bazında yaş tahminlerini gösterir. Çıkarım bilgisayarın CPU’sunda yapılır. Uygulama yüklenen görüntüleri harici servise göndermez.

## Windows’ta çalıştırma

Sanal ortam ve modeller kuruluysa PowerShell’i proje klasöründe açıp çalıştırın.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Tarayıcı adresi [127.0.0.1:8501](http://127.0.0.1:8501). Sunucuyu durdurmak için çalıştırdığınız terminalde **Ctrl+C** kullanın.

### Başka bir bilgisayarda ilk kurulum

Windows x64 ve Python 3.12 ile doğrulandı. PowerShell’i proje klasöründe açın. Sanal ortamın yorumlayıcısını doğrudan çağırdığınız için etkinleştirme betiği gerekmez.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 setup_models.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

İlk kurulum internet erişimi kullanır. Beş modelin dosyaları toplam yaklaşık 411 MB yer kaplar. Kurulum betiği ONNX dosyalarını sabit depo sürümlerinden, OpenVINO FP16 dosyalarını 2023.0 dağıtımından alır. ONNX için SHA-256, Intel dosyaları için SHA-384 özeti denetlenir. İndirme kesilirse aynı komutu yeniden çalıştırın. Doğrulanmış dosyalar yeniden kullanılabilir. Kurulum tamamlandığında analiz çevrimdışı çalışır.

Bağımlılık sürümleri [requirements.txt](requirements.txt) içindedir. Streamlit ve pandas arayüzü, Pillow ve defusedxml dosya okuma ile metaveriyi, NumPy ve OpenCV görüntü işlemlerini, ONNX Runtime ile OpenVINO ise model çıkarımını sağlar.

### Content Credentials kurulumu

Windows x64 ve Python 3.12 için `requirements.txt`, resmî `c2pa-python` paketini ve pip üzerinden onun bağımlılıklarını kurar. Paket Windows x64 için hazır bir wheel içerir. Var olan sanal ortamı güncellemek ve yüklemeyi kontrol etmek için PowerShell’de proje klasöründen çalıştırın. [c2pa-python paketi](https://pypi.org/project/c2pa-python/0.39.1/)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import c2pa; print(c2pa.sdk_version())"
```

İmzalayan sertifikasının ve varsa zaman damgası sertifikasının güvenini değerlendirmek için C2PA’nın resmî listelerini bir kez `c2pa_trust` klasörüne indirin. Listeler yerel kurulum dosyalarıdır. [Resmî güven listeleri](https://github.com/c2pa-org/conformance-public/tree/main/trust-list)

```powershell
New-Item -ItemType Directory -Path c2pa_trust -Force | Out-Null
$c2paList = 'https://raw.githubusercontent.com/c2pa-org/conformance-public/main/trust-list'
Invoke-WebRequest "$c2paList/C2PA-TRUST-LIST.pem" -OutFile c2pa_trust/C2PA-TRUST-LIST.pem
Invoke-WebRequest "$c2paList/C2PA-TSA-TRUST-LIST.pem" -OutFile c2pa_trust/C2PA-TSA-TRUST-LIST.pem
```

**Dosya etiketleri → Content Credentials** bölümü JPEG’in gömülü manifestini orijinal baytlardan okur. İmzayı, dosya bütünlüğünü ve sertifika güvenini yerel olarak denetler. Uzak manifest ve çevrimiçi sertifika durum sorguları kapalıdır. Güven listeleri eksikse kütüphane manifesti okuyabilir ancak sertifika güvenini belirleyemediğinde uygulama kaydı doğrulanmamış olarak gösterir. Dosya adı eşleşmesi **Diğer ipuçları** altında yer alır ve C2PA sonucunu etkilemez. [SDK doğrulama ayarları](https://github.com/contentauth/c2pa-python/blob/main/docs/context-settings.md)

## Altı gereksinimin uygulaması

| Gereksinim | Kullanıcıya sunulan işlev | Modül |
|---|---|---|
| US-01 · Yükleme | JPEG/JPG, PNG ve GIF içeriğini Pillow ile doğrular, ilk kareyi çözer. GIF kareleri 1’den başlar. Seçilen kare çözüldükten sonra aynı RGB görüntüsü önizlemeye ve analize girer. Yeni dosyada önceki kare ve rapor temizlenir. | [dosya.py](inceleme/dosya.py), [app.py](app.py) |
| US-02 · Kopyala-yapıştır | ORB noktalarını aynı kare içinde eşleştirir. Geometrik olarak tutarlı bölge çiftlerini renk ve A/B harfleriyle işaretler. | [kopya.py](inceleme/kopya.py) |
| US-03 · İki AI modeli | EfficientNet-B0 ve Swin Transformer kendi ön işlemleriyle ayrı çıkarım yapar. Kapsam dışı girişte veya model hatasında ilgili kart gerekçeyi gösterir. | [yapay_zeka.py](inceleme/yapay_zeka.py), [onnx.py](inceleme/onnx.py) |
| US-04 · Dosya etiketleri | JPEG’in gömülü Content Credentials kaydını yerel olarak doğrular. RGB dönüşümünden önce EXIF metinlerini, XMP alan ve özniteliklerini, PNG metin parçalarını okur. Eşleşmelerde tam alan yolunu ve değeri gösterir. | [kimlik_bilgisi.py](inceleme/kimlik_bilgisi.py), [etiket.py](inceleme/etiket.py), [dosya.py](inceleme/dosya.py) |
| US-05 · Kişi sayımı | YOLOX-S’in COCO `person` sınıfıyla kişi kutularını bulur, örtüşen adayları eler ve kutuları soldan sağa numaralandırır. | [kisiler.py](inceleme/kisiler.py) |
| US-06 · Yaş tahmini | Görünür yüzleri kişi kutularıyla bire bir eşleştirir. Her kişi için tahmini yaş veya “Tahmin edilemedi” ve gerekçesi gösterilir. | [kisiler.py](inceleme/kisiler.py) |

[analiz.py](inceleme/analiz.py) analizleri çağırır. [sonuc.py](inceleme/sonuc.py) sonuç ve hatayı bileşen bazında taşır. Yüz veya yaş analizi başarısız olduğunda tespit edilmiş kişi kutuları korunur. Dosya boyutu üst sınırı 25 MB, görüntü alanı üst sınırı 20 megapikseldir. Seçilen karenin EXIF yönü uygulanır ve şeffaf alanları beyaz zemin üzerinde gösterilir.

## Modeller, ağırlıklar ve kapsam

| Model / yayıncı | Eğitim veya kullanım alanı ve çıktı | Ağırlık kaynağı ve kullanım koşulu |
|---|---|---|
| AI Image Analyzer v2 · EfficientNet-B0 · Shayon Sarker | Defactify ve Tiny-GenImage üzerinde fotoğraflar ile GAN/difüzyon üretimlerini ayırmak için eğitildi. Merkezden kare kırpım, 256 px Lanczos, JPEG kalite 95, ardından 192 px bilinear ve ImageNet normalizasyonu kullanılır. İki olasılıktan `ai` sınıfının değeri alınır. | Değiştirilmemiş `detector_v2.onnx`. CC BY-NC-SA 4.0, atıf ve ticari olmayan kullanım, uyarlamalarda aynı lisans. [Model ve ağırlıklar](https://huggingface.co/ShayonSarker/ai-image-analyzer-weights/tree/f29b77bb9f4acb6d80091f490fb6fbd3f1d309c0) · [Eğitim ve çıktı](https://huggingface.co/ShayonSarker/ai-image-analyzer-weights) · [Lisans](https://huggingface.co/ShayonSarker/ai-image-analyzer-weights/blob/main/LICENSE.md) |
| SDXL Detector · Swin Transformer · Organika | Wikimedia görüntüleri ve bunların açıklamalarından SDXL ile üretilen eşleri üzerinde ince ayar yapıldı. RGB kare 224 × 224 bikübik ölçeklenir ve ImageNet değerleriyle normalleştirilir. İki logite softmax uygulanır, 0 numaralı `artificial` sınıfı gösterilir. Diğer üreticilere genelleme değişkendir. | Değiştirilmemiş `onnx/model.onnx`. CC BY-NC 3.0, atıf ve ticari olmayan kullanım. [Model kartı](https://huggingface.co/Organika/sdxl-detector) · [ONNX, sınıflar ve ön işlem](https://huggingface.co/Organika/sdxl-detector/tree/b37fede8562cb72b89ec201c0987f96ba21b518a/onnx) · [Lisans](https://creativecommons.org/licenses/by-nc/3.0/) |
| YOLOX-S · Megvii / OpenCV Zoo | COCO nesne dedektörü. Oran korunarak 640 × 640 RGB giriş hazırlanır. Kişi sınıfında nesne ve sınıf skorlarının çarpımı için eşik 0,40, kutular arası NMS eşiği 0,45’tir. | `object_detection_yolox_2022nov.onnx`. Apache 2.0. [Ağırlık deposu](https://huggingface.co/opencv/object_detection_yolox) · [Lisans](https://github.com/opencv/opencv_zoo/blob/main/models/object_detection_yolox/LICENSE) |
| face-detection-retail-0004 · Intel | SqueezeNet tabanlı SSD, tam görüntüde ve kişi kutularının üst bölümünde yüz arar. Yüz kutularıyla kişi kutuları farklı renklerde gösterilir. | Open Model Zoo FP16. Apache 2.0. [Model bilgisi](https://docs.openvino.ai/2023.3/omz_models_model_face_detection_retail_0004.html) · [Ağırlık adresleri ve özetler](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/face-detection-retail-0004/model.yml) |
| age-gender-recognition-retail-0013 · Intel | 62 × 62 BGR yüz görüntüsünden `fc3_a × 100` ile yaş kestirimi yapar. Uygulama yalnızca yaş çıkışını okur. Eğitim kapsamı 18–75 yaştır. | Open Model Zoo FP16. Apache 2.0. [Model bilgisi](https://docs.openvino.ai/2023.3/omz_models_model_age_gender_recognition_retail_0013.html) · [Ağırlık adresleri ve özetler](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/age-gender-recognition-retail-0013/model.yml) · [Intel model lisansı](https://github.com/openvinotoolkit/open_model_zoo/blob/master/LICENSE) |

Tam indirme adresleri ve beklenen dosya özetleri [setup_models.py](setup_models.py) içindedir.

### Bulguları yorumlama

- **Kopyala-yapıştır.** Uzun kenarı en çok 1200 piksel olan karede yakın noktalar elenir. Karşılıklı Hamming eşleşmesi ve komşu mesafe oranı filtresinden geçen adaylar RANSAC ile sınanır. Bir bölgede en az sekiz tutarlı eşleşme, iki uçta da mekânsal yayılım ve yeterli alan aranır. A/B harfleri eşleşmenin iki ucudur. Doğal tekrarlar yanlış alarm üretebilir, küçük veya dokusuz kopyalar kaçabilir.
- **Yapay üretim.** İki modelin sınıf skorları ayrı okunmalıdır. İkisi de tüm görüntünün üretim kökeniyle ilgilidir. Yerel fotomontajın, yüz değişiminin veya her türlü düzenlemenin olasılığını ölçmezler. Kullanıcı “Belge, çizim veya grafik” seçtiğinde, kısa kenar 32 pikselden küçük olduğunda veya kare tek renkli olduğunda skor gösterilmez. İçerik türü kullanıcı seçimidir.
- **Dosya etiketleri.** Örneğin bir üretici adı, IPTC dijital kaynak türü veya tanınan üretim parametreleri eşleşme oluşturabilir. Üretim aracı bildirimi silinebilir, eklenebilir veya başka bir dosyadan kalabilir. Etiket sonucu model skorlarına katılmaz.
- **Yaş.** Yüzün kişi içindeki konumu ve örtüşmesi eşleştirmeyi belirler. Orijinal karede genişliği 62 pikselin altında olan yüzler ve model aralığı dışındaki çıktılar için tahmin gösterilmez. Model kişinin yetişkin olduğunu doğrulayamaz. Çocuk görüntülerinde yaş çıktısı güvenilir değildir.

## Otomatik testler

Bağımlılıkları kurduktan sonra proje klasöründe çalıştırın.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```

Testler örnek görüntüleri bellekte oluşturur. Dosya doğrulamayı, etiket taramasını ve bir model dosyası eksikken diğer analizlerin sonuç döndürmesini denetler. Testleri çalıştırmak için model ağırlıklarını indirmeniz gerekmez.

## US-02 alan raporu

Analiz, uzun kenarı en fazla 1200 piksele indirilmiş karede ORB ve RANSAC ile çalışır. Bir gruptaki noktaların çoğunda yakın çevrede çok benzer bir üçüncü yama varsa grup elenir. Bu filtre düzenli dokulardaki yanlış alarmları azaltabilir, ancak tekrarlı dokuya yapılmış gerçek kopyaları da kaçırabilir.

Her çiftin iki ucundaki doğrulanmış noktaları çevreleyen dışbükey çokgenler, yatay ve dikey ölçek ayrı uygulanarak orijinal piksel koordinatlarına taşınır. **Tahmini şüpheli alan (%) = 100 × birleşim maskesindeki beyaz piksel sayısı / orijinal karedeki toplam piksel sayısı.** İşaretlenmeyen yüzde bu değerin 100’den farkıdır. Örtüşmeler toplamda bir kez sayılır. Tabloda her uç için sol üst köşe (x, y), genişlik, yükseklik, piksel alanı ve alan yüzdesi gösterilir.

Maske eşleşmeler arasındaki boşlukları kapsayabilir ve yapıştırılan parçanın kenarlarına ulaşmayabilir. Yüzde sahtecilik olasılığını ölçmez. İşaretlenmeyen alanın özgünlüğü ve kopyalamanın yönü belirsizdir. 16’dan az ORB noktası bulunan karelerde değerlendirme için yetersiz özellik durumu gösterilir.

## Çalıştırılan kontroller

Windows, Python 3.12.7 ve CPU kullanıldı. Yerel Streamlit sunucusunda Chrome ile dosya yükleme, **Analiz Et** ve sonuç sekmeleri çalıştırıldı.

| Girdi veya durum | Gözlenen sonuç |
|---|---|
| İki kişinin yer aldığı `zidane.jpg` | 2 kişi kutusu, 2 ayrı yüz eşleşmesi. Yaş çıktıları 26 ve 40. Yapay üretim sınıf skorları EfficientNet-B0 için %15,61 ve Swin için %98,68. Modeller aynı fotoğrafta ayrıştı. |
| `bus.jpg` sokak fotoğrafı | 4 kişi. İkisinde yüz bulunamadı, diğer ikisinde yüz genişliği 62 pikselin altındaydı. Dört satırda “Tahmin edilemedi” görüldü. Ayrıca iki görünür yüz kapatılıp bileşen yeniden çalıştırıldığında 4 kişi ve 0 yüz bulundu. |
| Kişisiz `chelsea.png` | 0 kişi. Yaş tahmini uygulanmadı. |
| Kontrollü kopya | Kedi fotoğrafında (35, 40) konumundan alınan 120 × 115 piksellik doku (260, 150) konumuna yapıştırıldı. Bir bölge çifti ve 170 geometrik eşleşme işaretlendi. |
| İki kareli GIF | Özgün ilk karede şüpheli bölge çıkmadı. İkinci kareye geçişte önceki rapor kaldırıldı. Yeniden analizde bir çift ve 171 eşleşme bulundu. |
| EXIF, XMP ve PNG metni | Eklenen JPEG EXIF `Software = Adobe Firefly`, XMP `Generator = Midjourney`, PNG `Software = Stable Diffusion` ve XMP `DigitalSourceType` alanının tam değeri arayüzde görüldü. Etiketsiz örnekte istenen yokluk mesajı çıktı. GIF XMP uzantısı ve iki parçaya ayrılmış JPEG XMP ayrıca modül üzerinden okundu. |
| Bozuk JPEG ve desteklenmeyen BMP | Türkçe hata gösterildi, düğme devre dışı kaldı ve önceki sonuçlar kaldırıldı. |
| Kapsam ve hata yalıtımı | Grafik türü seçilince iki model kartı da gerekçe gösterdi. Ayrı bileşen kontrolünde Swin dosyası erişilemezken EfficientNet, ORB ve kişi analizi sonuç verdi. Yaş dosyası erişilemezken iki kişi ve iki yüz eşleşmesi korundu. |

Bu denemeler uygulamanın işlevsel akışını doğrular. Gerçek yaşlara göre hata ölçümü veya etiketli bir veri kümesinde sahtecilik doğruluğu ölçümü yapılmadı. Denemelerde kullanılan fotoğrafların kaynakları [Ultralytics örnekleri](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/assets) ve [scikit-image örnek verileri](https://github.com/scikit-image/scikit-image/tree/v0.24.0/skimage/data) depolarıdır.
