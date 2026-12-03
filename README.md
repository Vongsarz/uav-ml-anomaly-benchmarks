# Makine Öğrenmesi & İHA Anomali Tespiti Çalışmaları

Farklı makine öğrenmesi modellerini aynı veri ve katı doğrulama koşullarında karşılaştırdığım, **veri sızıntısı (data leakage)**, **dengesiz veri metrikleri**, **gerçek İHA uçuş telemetrisi**, **hiperparametre optimizasyonu** ve **öğrenme eğrilerini** grafikli raporlarla belgelediğim çalışma deposu.

---

## Öne Çıkan Çalışma: İHA Sensör / Anomali Tespiti (`uav_sensor_anomaly/`)

Bu çalışma 3 aşamalı bir mühendislik hikâyesi olarak kurgulandı:

1. **Aşama 1 — Sentetik İHA Sensör Arıza Benchmark'ı:**
   80 bağımsız uçuşta 4 arıza tipi (`motor_degradation`, `gps_spoofing`, `imu_drift`, `battery_sag`) üzerinde **8 model** (Baseline + Denetimsiz + Denetimli) karşılaştırıldı. Dengesiz veride `Accuracy` tuzağı ve alan bilgisine dayalı çapraz kontrol özellikleri gösterildi.
   - Rapor: [uav_sensor_anomaly/reports/uav_anomaly_report.md](uav_sensor_anomaly/reports/uav_anomaly_report.md)
2. **Aşama 2 — Gerçek DJI İHA Telemetrisi vs. Spoofing:**
   Açık kaynak `lazy-universe/drone-telemetry-unsupervised` veri setinden **19 gerçek DJI uçuşu** (Inspire, Mavic, Matrice, Phantom) ve **5 zorluk seviyesinde 20 spoofing uçuşu** (`baseline` → `hard`) indirildi. Konum ezberleme (`lat/lon/altitude`) ve örnekleme hızı (`dt`) sızıntılarını engellemek için tüm uçuşlar **1 Hz**'e yeniden örneklendi ve yalnızca konumdan bağımsız kinematik özellikler kullanıldı.
   - Rapor: [uav_sensor_anomaly/reports/real_uav_anomaly_report.md](uav_sensor_anomaly/reports/real_uav_anomaly_report.md)
3. **Aşama 3 — Uçuş-Bazlı CV ile Hiperparametre Optimizasyonu & Öğrenme Eğrileri:**
   5-katlı `StratifiedGroupKFold(groups=flight_id)` ile doğrulama eğrileri (`Validation Curves`), öğrenme eğrileri (`Learning Curves`) ve `RandomizedSearchCV` uygulanarak gerçek test uçuşlarında genelleme performansı artırıldı.
   - Rapor: [uav_sensor_anomaly/reports/real_uav_tuning_report.md](uav_sensor_anomaly/reports/real_uav_tuning_report.md)

### Gerçek DJI Uçuşlarında Temel İlerleme Özeti (Görülmemiş 10 Test Uçuşu)

| Aşama / En İyi Model | Test F1 | PR-AUC | Flight ROC-AUC | Overfit Farkı (`Train − Test`) | Tahmin Hızı (`ms/1k`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Başlangıç — HistGBM (21 uçuş, varsayılan) | 0.8398 | 0.9497 | 1.0000 | 0.1602 | 8.95 |
| Başlangıç — Random Forest (21 uçuş, varsayılan) | 0.8573 | 0.9910 | 1.0000 | 0.1422 | 67.24 |
| **Final — HistGBM (29 uçuş, Group-CV Optimize)** | **0.9555** | **0.9986** | **1.0000** | **0.0445** | **12.75** |

---

## Repo Yapısı

```text
.
├── ROADMAP.md                               # ML öğrenme yol haritası, model seçimi & hiperparametre rehberi
├── compare_models.py                        # Klasik tablosal veri setleri (iris/wine/breast_cancer/digits) CV benchmark'ı
├── requirements.txt                         # Python bağımlılıkları
└── uav_sensor_anomaly/
    ├── README.md                            # İHA projesinin detaylı açıklaması
    ├── src/
    │   ├── generate_uav_data.py             # Çoklu uçuş sentetik İHA telemetri üreticisi
    │   ├── features.py                      # Fiziksel çapraz kontrol özellik mühendisliği
    │   ├── train_and_compare.py             # Sentetik veri 8-model benchmark & rapor üretici
    │   ├── download_real_dji_data.py        # Gerçek DJI + spoofing CSV paralel indiricisi
    │   ├── real_uav_benchmark.py            # 1 Hz yeniden örnekleme + gerçek veri benchmark'ı
    │   └── real_uav_tuning.py               # StratifiedGroupKFold tuning, validation & learning curves
    └── reports/
        ├── uav_anomaly_report.md            # Sentetik benchmark raporu + figures/
        ├── real_uav_anomaly_report.md       # Gerçek DJI benchmark raporu + figures_real/
        └── real_uav_tuning_report.md        # Hiperparametre & öğrenme eğrisi raporu + figures_tuning/
```

---

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt

# 1) Sentetik İHA Sensör/Anomali Benchmark'ı
python uav_sensor_anomaly/src/train_and_compare.py

# 2) Gerçek DJI İHA Telemetrisi vs. Spoofing Benchmark'ı
python uav_sensor_anomaly/src/download_real_dji_data.py
python uav_sensor_anomaly/src/real_uav_benchmark.py

# 3) Gerçek Veride Hiperparametre Optimizasyonu & Öğrenme Eğrileri
python uav_sensor_anomaly/src/real_uav_tuning.py

# 4) Klasik Tablosal Benchmark
python compare_models.py --dataset breast_cancer
```
