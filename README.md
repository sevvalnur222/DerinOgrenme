# RealWaste – Derin Öğrenme Dersi Araştırması

Derin öğrenme dersi araştırması — Aralık 2026.

## Amaç
96×96 giriş kullanılarak dokuz atık sınıfının sınıflandırılması; temiz, düşük çözünürlük, JPEG ve bulanıklık koşullarının aynı test örneklerinde karşılaştırılması. Hazır CNN omurgaları ResNet50, DenseNet121, MobileNetV2 ve EfficientNetB0 (ImageNet ağırlıkları sabit, yalnız başlık eğitimi); özel CNN sıfırdan eğitilmektedir. Özel CNN-KA aynı mimariye ancak farklı eğitim veri akışına sahiptir.

## Gerçek deney özeti
- 4.752 görüntü, 9 sınıf; 3.326 eğitim / 713 doğrulama / 713 test.
- 5 ayrı mimari ve 6 konfigürasyon; 7 test koşulu (42 değerlendirme).
- En yüksek temiz makro F1: DenseNet121, %80,21.
- En yüksek ortalama bozulmuş makro F1: ResNet50, %66,55.
- Özgün CNN ortalama bozulmuş F1: %36,30; CNN-KA: %62,20. Fark +25,90 yüzde puan; eşleştirilmiş tabakalı bootstrap 500 tekrar, %95 aralık +22,93–+28,48 yp.
- Özel CNN toplam 204.137 parametre. Bu ana deney sonuçları tek tohumlu (42), tek veri setli CPU deneyinden elde edilmiştir; dış doğrulama yapılmamıştır. Hazır modeller fine-tune edilmemiştir.

## Ek deneyler (beş tohum, görülmeyen bozulmalar, adil karşılaştırma)
Ana deneyin sınırlılıklarını azaltmak için `realwaste_ek_deneyler.py` çalıştırılmıştır (Google Colab GPU, Python 3.13; ana deney CPU, Python 3.12). Bölme ve 713 görüntülük test kümesi ana deneyle aynıdır (`sonuclar/split_manifest.csv`).
- Tohumlar 42–46: Özgün CNN ve Özgün CNN-KA beş kez eğitilmiştir; hazır ağların başlıkları da beş tohumla yinelenmiştir.
- Eğitimde hiç kullanılmayan altı koşul: Gauss gürültüsü (σ=15, 30), yatay hareket bulanıklığı (7 ve 15 piksel), parlaklık çarpanı (0,6 ve 1,5).
- Adil karşılaştırma: hazır ağların sınıflandırma başlıkları da kalite artırımıyla eğitilmiştir (`-KA` satırları).
- Özgün CNN, KA − standart farkı (yp, ortalama ± std): eğitimde görülen bozulmalarda +20,14 ± 8,11 (5/5 tohum), görülmeyen altı koşulda +12,61 ± 1,94 (5/5); temiz görüntüde +1,99 ± 3,81 (3/5). Kazanç gürültü ve hareket bulanıklığında görülür, parlaklık değişimlerinde görülmez.
- Hazır ağlarda KA, görülen bozulmalarda +5,10 ile +16,71 yp kazanç sağlamıştır; KA'lı hazır ağlar Özgün CNN-KA'nın üzerinde kalmıştır.
- Ana deneyin tek tohumlu +25,90 yp farkı, beş tohumlu dağılımın üst tarafındadır; ek deney seed 42 sonucu donanım/sürüm farkı nedeniyle ana deneyle birebir aynı değildir (Özgün CNN temiz F1: %61,9 ve %66,98).

Çalıştırma (Colab veya GPU):
```
python realwaste_ek_deneyler.py --data-dir data --manifest sonuclar/split_manifest.csv --out ek_sonuclar
```
Betik her tohumdan sonra `ek_metrics.csv` dosyasını yazar ve yarıda kesilirse kaldığı yerden devam eder. Dört özet dosyası sonunda üretilir.

## Veri seti
Single, S., Iranmanesh, S., & Raad, R. (2023). RealWaste [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5SS4G  
https://archive.ics.uci.edu/dataset/908/realwaste  
https://github.com/sam-single/realwaste

Lisans: CC BY 4.0. Veri seti yaklaşık 657 MB olduğu için paket içinde kopyalanmamıştır. Kod önce UCI, ardından yazarların GitHub dağıtımını dener. İndirme otomatik gerçekleşmezse ZIP dosyasını `data/realwaste.zip` yoluna koyun. Model ImageNet ağırlıkları ilk çalıştırmada Keras tarafından indirilir.

## Çalıştırma
### Colab (önerilen)
`RealWaste_Colab.ipynb` dosyasını Google Colab'a yükleyin. Runtime > Change runtime type > T4 GPU seçebilirsiniz. Runtime > Run all. Notebook deney kodunu içerir. Colab sürümü ve GPU/CPU işlem sırası küçük sayısal farklılıklar yaratabilir. Notebook, yerel script ile yürütülen deneyin tekrarlanabilir sürümüdür; notebook arayüzü içinde ayrı bir eğitim çalıştırıldığı iddia edilmemektedir.

### Yerel CPU (Python 3.12)
```
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python realwaste_deney.py --data-dir data --out yeni_sonuclar --seed 42 --size 96 --batch 48 --head-epochs 20 --cnn-epochs 20 --bn-momentum 0.90 --cnn-monitor-start 5 --cnn-patience 5 --threads 5
```
Dört ön eğitimli referansın asıl koşusu 8 CPU iş parçacığıyla yapıldı; nihai özel çift 5 iş parçacığıyla çalıştırıldı. Metriklerin küçük farklarla değişebilmesi mümkündür. Aynı çıktı klasörüne yeniden başlamak için `--resume` veya yeni bir çıktı klasörü kullanın. Ayrı pilot geliştirme ayarları: `--models OzgunCNN OzgunCNN-KA --cnn-epochs 12 --bn-momentum 0.99 --cnn-monitor-start 0 --cnn-patience 4`.

## Dosyalar ve doğrulanabilir kanıt
`sonuclar/` klasöründe tam eğitim ve değerlendirme kayıtları bulunur:
- `metrics.csv`: 42 model/koşul satırı. Accuracy, macro precision, recall, F1, test n ve ayrı deneye ait ölçüm süreleri.
- `class_metrics.csv`: 378 model/koşul/sınıf satırı.
- `predictions.csv`: 29.946 eşleştirilmiş görüntü tahmini.
- `split_manifest.csv`, `split_counts.csv`, `audit.json`: veri denetimi ve bölme kanıtı.
- `history.csv`, `models.csv`: nihai eğitim epokları, model parametreleri.
- `paired_bootstrap.csv`, `robustness_summary.csv`: kalite artırımı analizi.
- `latency.csv`: eğitim bittikten sonra ortak 48 görüntülük mini-yığında ayrı CPU çıkarım ölçümü (5 intra-op iş parçacığı). `metrics.csv` içindeki süreler, koşu sırasında CPU yükünden etkilenebildiği için doğrudan hız kıyası için kullanılmamalıdır.
- `cm_*.csv`: her model ve koşul için 9×9 karışıklık matrisi.
- `pilot_*.csv`: ilk özel ağ geliştirme koşusu, nihai sonuçlara dahil değil. İlk denemenin test çıktısı otomatik üretildiğinden nihai test tamamen dış, hiç gözlenmemiş bir geliştirme kümesi değildir.
- `ek_sonuclar/` (ek deneyler): `ek_metrics.csv` (tohum × model × koşul, 650 satır), `ek_model_ozet.csv`, `ek_fark_ozet.csv`, `ek_kosul_ozet.csv`, `ek_seed_ozet.csv`.
- `*.keras`: iki özel CNN'in kaydedilmiş tam modelleri ve dört transfer modelinin eğitilmiş sınıflandırma başlıkları. Hazır omurga dosyaları paket boyutu nedeniyle dahil edilmemiştir; `realwaste_deney.py` içindeki `transfer()` fonksiyonu ile ImageNet omurgası tekrar kurulur.
- `config_transfer_pilot.json`, `config_final_custom.json`: gerçekten kullanılan ayarlar.

Makaledeki grafikler Word'de düzenlenebilir ve değerleri gömülü çalışma kitaplarında saklanır; açık sonuç dosyalarından da doğrulanabilir. `sonuclar` altındaki PNG grafikler hızlı inceleme amaçlıdır; makaledeki veri grafikleri PNG olarak yerleştirilmemiştir.

## Bilimsel yorum ve sınır
Temiz model performansı tek başına bozulma dayanıklılığını açıklamamaktadır. Kalite artırımı özgün mimarinin bozulma ortalama F1'ini artırmıştır ancak bu, yeni bir atık tesisinde aynı iyileşmenin garantisi değildir. Ek deneylerde eğitim tohumları (beş tohum) ve görülmeyen sentetik bozulmalar incelenmiştir; farklı veri bölmeleri, görüntü boyutu, parlaklık/kontrast artırımı ve gerçek kamera koşullarında ek deney gereklidir. Yakın kopyalara yönelik tam algısal benzerlik kontrolü yapılmamıştır. Kaynakça APA 7 yazar–yıl sistemiyle hazırlanmıştır. Literatür taraması 21 Aralık 2026'da Web of Science, Scopus ve Google Scholar'da yapılmıştır (sorgular makalede Bölüm 2.3'te verilmiştir); kapsamlı kayıt dışa aktarımı ve çift bağımsız tarama yapılmamıştır.

Ayrı CPU çıkarım ölçümünü yinelemek için `python cikarim_suresi_olcumu.py --data-dir data --results sonuclar --out latency_yeni.csv --threads 5` komutunu çalıştırın. Model başlıkları ve özel CNN ağırlıkları `sonuclar` altında bulunur; hızın karşılaştırıldığı koşu sırasında başka eğitim çalıştırmayın.
