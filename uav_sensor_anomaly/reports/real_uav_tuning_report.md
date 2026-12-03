# Gerçek DJI İHA Verisi — Hiperparametre Optimizasyonu & Öğrenme Eğrileri Raporu

## 1. Deney Tasarımı (Sıfır Uçuş Sızıntısı)

Önceki benchmark çalışmasında (`real_uav_anomaly_report.md`) ağaç tabanlı modellerin eğitim setinde `Train_F1 ≈ 1.000` alırken görülmemiş test uçuşlarında `0.14–0.16` civarında ezberleme (overfitting) farkı gösterdiği tespit edilmişti.

Bu çalışmada:
* **Geliştirme Kümesi (Dev):** 29 uçuş üzerinde **5-katlı `StratifiedGroupKFold(groups=flight_id)`** kullanıldı. Hiçbir uçuş hem eğitim hem doğrulama katına düşmedi.
* **Test Kümesi:** 10 bağımsız uçuş hiperparametre araması boyunca **hiç görülmedi**; yalnızca final değerlendirmede kullanıldı.
* **Arama Yöntemi:** `RandomizedSearchCV` ile düzenlileştirme (regularization) odaklı parametre uzayı tarandı.

---

## 2. Doğrulama Eğrileri (Validation Curves — Hiperparametre Etkisi)

### Random Forest (`max_depth` ve `min_samples_leaf`)
Derinlik (`max_depth`) arttıkça `Train F1` hızla 1.00'a yapışırken, `min_samples_leaf` büyütüldüğünde ağaçların tekil gürültülü saniyeleri ezberlemesi engellenir:

![RF Validation Curves](figures_tuning/01_rf_validation_curves.png)

### HistGradientBoosting (`l2_regularization` ve `min_samples_leaf`)
Boosting modellerinde `l2_regularization` (yaprak ağırlıklarına L2 cezası) ve `min_samples_leaf` (bir yaprakta bulunması gereken minimum örnek sayısı) overfitting'i kontrol eden temel fren mekanizmalarıdır:

![HGB Validation Curves](figures_tuning/02_hgb_validation_curves.png)

---

## 3. Bulunan En İyi Hiperparametreler (5-Katlı Uçuş-Bazlı CV)

* **Random Forest (En iyi Group-CV F1 = `0.9715`):**
  `{'n_estimators': 350, 'min_samples_leaf': 35, 'max_samples': 0.75, 'max_features': 'sqrt', 'max_depth': 8}`
* **HistGradientBoosting (En iyi Group-CV F1 = `0.9929`):**
  `{'min_samples_leaf': 60, 'max_leaf_nodes': 25, 'max_iter': 300, 'max_depth': 6, 'learning_rate': 0.04, 'l2_regularization': 2.0}`

---

## 4. Optimizasyon Öncesi vs. Sonrası Karşılaştırma (Görülmemiş Test Uçuşları)

| Model                      |   Precision |   Recall |   Test_F1 |   PR-AUC |   ROC-AUC |   Flight_ROC_AUC |   Train_F1 |   Overfit_Fark |   Train_s |   Infer_ms_1k |
|:---------------------------|------------:|---------:|----------:|---------:|----------:|-----------------:|-----------:|---------------:|----------:|--------------:|
| Random Forest (Varsayılan) |      0.9938 |   0.8559 |    0.9197 |   0.9979 |    0.999  |                1 |     0.9992 |         0.0795 |     1.311 |         80.83 |
| Random Forest (Optimize)   |      0.978  |   0.8485 |    0.9087 |   0.9942 |    0.9971 |                1 |     0.9868 |         0.0782 |     1.75  |        103.11 |
| HistGBM (Varsayılan)       |      0.9941 |   0.8962 |    0.9426 |   0.9988 |    0.9994 |                1 |     1      |         0.0574 |     4.218 |         11.64 |
| HistGBM (Optimize)         |      0.9931 |   0.9206 |    0.9555 |   0.9986 |    0.9993 |                1 |     1      |         0.0445 |     4.487 |         12.75 |

![Before After Tuning](figures_tuning/04_before_after_tuning.png)

### Zorluk Seviyesine Göre Yakalama Oranı (Test Recall)

| Zorluk Seviyesi   |   Test 1Hz Örnek |   RF Varsayılan |   RF Optimize |   HistGBM Varsayılan |   HistGBM Optimize |
|:------------------|-----------------:|----------------:|--------------:|---------------------:|-------------------:|
| baseline          |              430 |          1      |        1      |               0.993  |             1      |
| easy              |              136 |          1      |        1      |               1      |             1      |
| geometry          |              139 |          0.9928 |        0.9712 |               1      |             1      |
| medium            |              135 |          0.0148 |        0.0148 |               0.3037 |             0.4519 |
| hard              |              104 |          0.9808 |        0.9423 |               0.9904 |             0.9904 |

---

## 5. Öğrenme Eğrileri (Learning Curves)

Eğitimde kullanılan uçuş sayısı arttıkça Train ve Test F1 eğrilerinin birbirine yaklaşması, modelin daha fazla uçuş verisinden ne kadar fayda sağladığını gösterir:

![Learning Curves](figures_tuning/03_learning_curves.png)

---

## 6. Temel Mühendislik Çıkarımları

1. **Overfitting Farkındaki Değişim:**
   * **Random Forest:** `Overfit_Fark` `0.0795` → **`0.0782`**, `Test_F1` `0.9197` → **`0.9087`**
   * **HistGradientBoosting:** `Overfit_Fark` `0.0574` → **`0.0445`**, `Test_F1` `0.9426` → **`0.9555`**
2. **Neden Uçuş-Bazlı CV (`StratifiedGroupKFold`) Zorunlu?**
   Klasik `StratifiedKFold` kullanılsaydı aynı uçuşun komşu saniyeleri hem train hem validation'a düşeceği için arama en derin (en çok ezberleyen) ağaçları "en iyi" sanacaktı. `StratifiedGroupKFold`, gerçekten görülmemiş uçuşlarda genelleme yapan daha sade/düzenlileştirilmiş ağaçları seçmeyi sağladı.
3. **Öğrenme Eğrisi Yorumu:**
   Eğitim uçuş sayısı 29'a yaklaştıkça Test F1 hâlâ yukarı eğilim gösteriyorsa, yalnızca hiperparametre ayarı değil **daha fazla çeşitli gerçek uçuş verisi eklemek** de performansı artırmaya devam edecektir.
