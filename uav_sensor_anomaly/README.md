# İHA Sensör / Anomali Tespiti — Çoklu Model Karşılaştırması

Bu proje, çoklu İHA uçuşlarına ait sensör telemetrisi üzerinde **denetimsiz (unsupervised)** ve **denetimli (supervised)** makine öğrenmesi modellerini aynı uçuş-bazlı test koşullarında karşılaştırır ve otomatik olarak görsel + Markdown raporu üretir.

## Neden Bu Proje?
İHA anomali tespiti gerçek dünyadaki birçok kritik ML kuralını aynı anda öğretir:
* **Dengesiz Veri (~%5 anomali):** `Accuracy` metriğinin nasıl yanılttığını (`DummyClassifier` örneğiyle) ve neden **PR-AUC, F1, Recall** kullanılması gerektiğini gösterir.
* **Uçuş Bazlı Veri Bölme (`GroupShuffleSplit`):** Aynı uçuşun örneklerinin hem eğitim hem test kümesine düşerek veri sızıntısı (data leakage) oluşturmasını engeller.
* **Alan Bilgisi (Feature Engineering):** GPS–Barometre irtifa farkı, motor RPM dengesizliği ve güç tüketimi gibi fiziksel çapraz kontrol özellikleri eklenir.
* **İki Paradigma Karşılaştırması:**
  * *Denetimsiz (sadece normal uçuşlarla eğitilir):* `IsolationForest`, `LocalOutlierFactor`, `OneClassSVM`
  * *Denetimli (dengesiz ağırlıklandırma ile):* `LogisticRegression`, `SVM (RBF)`, `RandomForest`, `HistGradientBoosting`, `XGBoost`
* **Eşik Optimizasyonu & Açıklanabilirlik:** Validation uçuşlarında karar eşiği (threshold) ayarı ve `Permutation Importance` ile sensör önem analizi yapılır.

## Proje Yapısı
```text
uav_sensor_anomaly/
├── data/                       # Üretilen veya harici İHA telemetri CSV verisi
├── src/
│   ├── generate_uav_data.py    # 4 arıza tipli çoklu uçuş telemetri üreticisi
│   ├── features.py             # Fiziksel çapraz kontrol özellik mühendisliği
│   └── train_and_compare.py    # Eğitim, değerlendirme, grafik ve rapor üretimi
├── reports/
│   ├── figures/                # Otomatik üretilen 6 adet grafik
│   ├── model_comparison.csv    # Tüm metriklerin CSV çıktısı
│   └── uav_anomaly_report.md   # GitHub'da doğrudan okunabilir detaylı rapor
└── README.md
```

## Çalıştırma
Repo kök klasöründen:
```bash
# 1) Sentetik İHA Sensör/Anomali Benchmark'ı
python uav_sensor_anomaly/src/train_and_compare.py

# 2) Gerçek DJI İHA Telemetrisi vs. Spoofing Benchmark'ı (otomatik indirir & raporlar)
python uav_sensor_anomaly/src/download_real_dji_data.py
python uav_sensor_anomaly/src/real_uav_benchmark.py

# 3) Gerçek Veride Hiperparametre Optimizasyonu, Doğrulama & Öğrenme Eğrileri
python uav_sensor_anomaly/src/real_uav_tuning.py
```

## Raporlar
* **Sentetik İHA Arıza Raporu:** [reports/uav_anomaly_report.md](reports/uav_anomaly_report.md)
* **Gerçek DJI İHA vs. Spoofing Raporu:** [reports/real_uav_anomaly_report.md](reports/real_uav_anomaly_report.md)
* **Hiperparametre Optimizasyonu & Öğrenme Eğrileri Raporu:** [reports/real_uav_tuning_report.md](reports/real_uav_tuning_report.md)
