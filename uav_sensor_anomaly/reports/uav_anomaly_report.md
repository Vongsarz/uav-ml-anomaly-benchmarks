# İHA Sensör / Anomali Tespiti — Model Karşılaştırma Raporu

## 1. Problem Tanımı ve Veri Seti Özeti

Bu çalışmada çoklu İHA uçuşlarından elde edilen sensör telemetrisi (IMU, barometre, GPS, 4 motor RPM, batarya gerilim/akım, ESC sıcaklığı ve titreşim) üzerinde **anomali / arıza tespiti** problemi ele alınmıştır.

* **Toplam Örnek:** 14,400 zaman adımı (80 bağımsız uçuş)
* **Anomali Oranı:** %4.81 *(dengesiz veri seti — imbalanced)*
* **Bölme Stratejisi (Veri Sızıntısını Önleme):** Rastgele satır bölme yerine **uçuş bazlı katmanlı bölme** (`flight_id` + arıza tipi stratifikasyonu) kullanılmıştır. Böylece aynı uçuşa ait örnekler hem eğitim hem test kümesine düşmez ve tüm arıza tipleri her kümede temsil edilir:
  * **Train:** 8,640 satır (48 uçuş, anomali %4.51)
  * **Validation:** 2,160 satır (12 uçuş, anomali %6.02)
  * **Test:** 3,600 satır (20 uçuş, anomali %4.78)
* **Simüle Edilen Arıza Tipleri:** `motor_degradation`, `gps_spoofing`, `imu_drift`, `battery_sag`

![Sensör Dağılımları](figures/01_eda_sensor_distributions.png)

---

## 2. Özellik Mühendisliği ve Ön İşleme

* **Fiziksel Çapraz Kontrol Özellikleri:** Ham sensörlere ek olarak 9 adet alana özgü özellik eklendi (`alt_diff_gps_baro`, `speed_diff_gps_air`, `motor_rpm_mean/std/range`, `accel_magnitude`, `gyro_magnitude`, `power_watts`, `temp_per_amp`).
* **Ölçeklendirme ve Sızıntı Koruması:** Uç değerlere dayanıklı `RobustScaler`, ölçek duyarlı tüm modellerde (Logistic Regression, SVM, IsolationForest, LOF, OneClassSVM) yalnızca `Pipeline` içinde kullanılmıştır.
* **Denetimsiz Eğitim Kuralı:** `IsolationForest`, `LocalOutlierFactor` ve `OneClassSVM` modelleri **yalnızca normal uçuş örnekleriyle** eğitilmiş; hiç arıza etiketi görmeden test uçuşlarındaki anomalileri yakalamaları ölçülmüştür.

---

## 3. Model Karşılaştırma Tablosu (Görülmemiş Test Uçuşları)

| Model                 | Tip          |   Accuracy |   Precision |   Recall |     F1 |   ROC-AUC |   PR-AUC |   Train_F1 |   Overfit_Fark |   Train_s |   Infer_ms_1k |
|:----------------------|:-------------|-----------:|------------:|---------:|-------:|----------:|---------:|-----------:|---------------:|----------:|--------------:|
| Local Outlier Factor  | Unsupervised |     0.955  |      0.515  |   1      | 0.6798 |    1      |   1      |     0.6955 |         0.0157 |     0.229 |         49.29 |
| HistGradientBoosting  | Supervised   |     0.9997 |      1      |   0.9942 | 0.9971 |    1      |   1      |     1      |         0.0029 |     6.286 |          8.17 |
| One-Class SVM         | Unsupervised |     0.9419 |      0.4514 |   1      | 0.6221 |    1      |   0.9998 |     0.6596 |         0.0376 |     0.342 |         89.75 |
| SVM (RBF)             | Supervised   |     0.9997 |      1      |   0.9942 | 0.9971 |    1      |   0.9998 |     0.9987 |         0.0016 |     0.175 |         54.89 |
| Random Forest         | Supervised   |     0.9878 |      1      |   0.7442 | 0.8533 |    1      |   0.9995 |     1      |         0.1467 |     1.305 |         54.39 |
| Logistic Regression   | Supervised   |     0.9819 |      0.8242 |   0.7907 | 0.8071 |    0.9828 |   0.8761 |     0.9314 |         0.1243 |     0.075 |          1.75 |
| Isolation Forest      | Unsupervised |     0.9258 |      0.2727 |   0.3314 | 0.2992 |    0.874  |   0.2091 |     0.3609 |         0.0617 |     0.663 |         39.28 |
| Dummy (Most Frequent) | Baseline     |     0.9522 |      0      |   0      | 0      |    0.5    |   0.0478 |     0      |         0      |     0.001 |          0.09 |

> **Kritik Gözlem — Accuracy Tuzağı:** `Dummy (Most Frequent)` modeli her örneğe "Normal" diyerek **%95.22 Accuracy** elde etmiştir; ancak gerçekte **hiçbir arızayı yakalayamamıştır** (`Recall = 0.000`, `F1 = 0.000`). Bu nedenle dengesiz anomali problemlerinde **PR-AUC**, **F1-Score** ve **Recall** ana karar metrikleri olmalıdır.

![PR ve ROC Eğrileri](figures/02_pr_roc_curves.png)

![Model Karşılaştırması](figures/03_model_comparison.png)

---

## 4. Hata Matrisleri (Confusion Matrix)

En iyi denetimli model (**HistGradientBoosting**), en iyi denetimsiz model (**Local Outlier Factor**) ve doğrusal baseline (**Logistic Regression**) için test uçuşlarındaki hata matrisleri:

![Confusion Matrices](figures/04_confusion_matrices.png)

---

## 5. Karar Eşiği (Threshold) Optimizasyonu

İHA güvenliğinde varsayılan `0.50` olasılık eşiği her zaman optimal değildir. Veri sızıntısını önlemek için eşik değeri **Validation uçuşlarında** seçilmiş, ardından **Test uçuşlarında** doğrulanmıştır:

| Ayar (HistGradientBoosting) | Threshold | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Varsayılan Eşik | 0.50 | 1.0000 | 0.9942 | 0.9971 |
| Validation ile Optimize Edilmiş Eşik | 0.07 | 0.9942 | 1.0000 | 0.9971 |

![Threshold Tuning](figures/06_threshold_tuning.png)

---

## 6. Açıklanabilirlik (Permutation Importance) ve Arıza Tipi Analizi

En iyi modelin (**HistGradientBoosting**) karar verirken en çok güvendiği ilk 8 özellik:

| Feature            |   Importance |    Std |
|:-------------------|-------------:|-------:|
| gyro_magnitude     |       0.1361 | 0.005  |
| alt_diff_gps_baro  |       0.1052 | 0.0067 |
| battery_current_a  |       0.0847 | 0.0039 |
| esc_temp_c         |       0.0542 | 0.0055 |
| wind_speed_ms      |       0.0193 | 0.007  |
| baro_alt_m         |       0.0055 | 0.0019 |
| accel_x_ms2        |       0.0006 | 0.0003 |
| speed_diff_gps_air |       0.0002 | 0.0003 |

![Feature Importance](figures/05_feature_importance.png)

### Arıza Tipine Göre Yakalama Oranı (Test Recall)

| Arıza Tipi        |   Test Örnek |   HistGradientBoosting Recall |   Local Outlier Factor Recall |   Logistic Regression Recall |
|:------------------|-------------:|------------------------------:|------------------------------:|-----------------------------:|
| motor_degradation |           32 |                             1 |                             1 |                       1      |
| gps_spoofing      |           30 |                             1 |                             1 |                       1      |
| imu_drift         |           66 |                             1 |                             1 |                       0.4545 |
| battery_sag       |           44 |                             1 |                             1 |                       1      |

---

## 7. Teknik Çıkarımlar ve Öneriler

1. **Denetimli vs. Denetimsiz Seçim:**
   * Geçmiş arıza etiketleri mevcutsa **HistGradientBoosting** (`PR-AUC = 1.0000`, `F1 = 0.9971`) çok yüksek doğruluk ve düşük yanlış alarm oranı sunar.
   * Yeni/daha önce hiç görülmemiş (zero-day) arıza tiplerini yakalamak için etiket gerektirmeyen **Local Outlier Factor** (`PR-AUC = 1.0000`, `F1 = 0.6798`) hibrit güvenlik katmanı olarak devreye alınabilir.
2. **Alan Bilgisinin (Feature Engineering) Gücü:** `alt_diff_gps_baro`, `motor_rpm_range` gibi fiziksel çapraz kontrol özellikleri, ham sensörlere göre arıza sinyallerini doğrudan görünür kılar.
3. **Sonraki Adımlar:**
   * Zaman penceresi özellikleri (son 5–10 adımın hareketli ortalama/standart sapması) eklenerek erken arıza tespiti güçlendirilebilir.
   * Gerçek uçuş günlükleri (örn. PX4 `.ulg` / ALFA veri seti) `--csv` parametresiyle aynı pipeline'a bağlanabilir.
   * `Optuna` ile hiperparametre araması ve `SHAP` ile tekil uçuş açıklaması eklenebilir.
