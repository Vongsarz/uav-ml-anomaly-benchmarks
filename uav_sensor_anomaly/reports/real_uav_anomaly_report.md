# Gerçek DJI İHA Telemetrisi vs. Spoofing — Model Karşılaştırma Raporu

## 1. Veri Seti ve Gerçek Hayat Mühendislik Önlemleri

Bu çalışmada sentetik veri yerine **gerçek DJI İHA uçuş kayıtları** (Inspire 1/2, Mavic Pro/Air/2, Matrice 210/600, Phantom 3/4) ve **5 farklı zorluk seviyesinde spoofing/anomali uçuşları** (`baseline`, `easy`, `geometry`, `medium`, `hard`) kullanılmıştır.

* **Kaynak:** `lazy-universe/drone-telemetry-unsupervised` (GitHub açık kaynak veri seti)
* **Ham Veri:** 76,798 satır (39 uçuş)
* **1 Hz Yeniden Örnekleme Sonrası:** 11,743 zaman adımı (39 uçuş, anomali oranı %30.72)
* **Uçuş Bazlı Katmanlı Bölme (Sıfır Uçuş Sızıntısı):**
  * **Train:** 6,800 örnek (21 uçuş)
  * **Validation:** 2,195 örnek (8 uçuş)
  * **Test:** 2,748 örnek (10 uçuş)

### Gerçek Veride Tespit Edilip Engellenen 2 Kritik Sızıntı Tuzağı
1. **Konum / İrtifa Ezberleme Tuzağı (`latitude`, `longitude`, `altitude`):** Gerçek DJI uçuşları farklı coğrafyalardan (ör. Colorado), spoofing uçuşları başka koordinatlardan (ör. Tokyo) gelmektedir. Bu ham sütunlar modele verilseydi model uçuş fiziğini değil harita koordinatını ezberleyip sahte %100 skor alacaktı. Bu nedenle ham konum ve deniz seviyesi irtifası **tamamen çıkarıldı**.
2. **Örnekleme Hızı (`dt`) Tuzağı:** Gerçek DJI kayıtları düzensiz ~10 Hz, spoofer kayıtları ~2 Hz aralığındadır. Modelin sadece zaman adımını ezberlemesini önlemek için tüm uçuşlar **ortak 1 Hz ızgarasına** (açılar için dairesel `sin/cos` enterpolasyonuyla) yeniden örneklendi.

![Kinematik Dağılımlar](figures_real/01_real_eda_kinematics.png)

---

## 2. Model Karşılaştırma Tablosu (Görülmemiş Gerçek Test Uçuşları)

| Model                 | Tip          |   Accuracy |   Precision |   Recall |     F1 |   ROC-AUC |   PR-AUC |   Flight_ROC_AUC |   Train_F1 |   Overfit_Fark |   Train_s |   Infer_ms_1k |
|:----------------------|:-------------|-----------:|------------:|---------:|-------:|----------:|---------:|-----------------:|-----------:|---------------:|----------:|--------------:|
| Random Forest         | Supervised   |     0.913  |      0.9822 |   0.7606 | 0.8573 |    0.9954 |   0.991  |             1    |     0.9995 |         0.1422 |     1.313 |         67.24 |
| HistGradientBoosting  | Supervised   |     0.8886 |      0.8302 |   0.8496 | 0.8398 |    0.9744 |   0.9497 |             1    |     1      |         0.1602 |     3.742 |          8.95 |
| Local Outlier Factor  | Unsupervised |     0.7362 |      0.6599 |   0.4788 | 0.5549 |    0.8005 |   0.7208 |             1    |     0.7034 |         0.1484 |     0.236 |         37    |
| Logistic Regression   | Supervised   |     0.758  |      0.6541 |   0.6271 | 0.6403 |    0.7823 |   0.6659 |             0.92 |     0.7541 |         0.1138 |     0.107 |          2.01 |
| SVM (RBF)             | Supervised   |     0.7369 |      0.9955 |   0.2352 | 0.3805 |    0.735  |   0.6042 |             0.88 |     0.6664 |         0.286  |     1.49  |        686.68 |
| One-Class SVM         | Unsupervised |     0.6477 |      0.4758 |   0.25   | 0.3278 |    0.6866 |   0.5927 |             0.76 |     0.7789 |         0.4512 |     0.111 |         55.11 |
| Isolation Forest      | Unsupervised |     0.6739 |      0.587  |   0.1716 | 0.2656 |    0.4075 |   0.4195 |             0.4  |     0.4502 |         0.1846 |     0.821 |         50.7  |
| Dummy (Most Frequent) | Baseline     |     0.6565 |      0      |   0      | 0      |    0.5    |   0.3435 |             0.5  |     0      |         0      |     0.002 |          0.11 |

> **Notlar:**
> * `Flight_ROC_AUC`: Her test uçuşundaki 1 Hz anomali skorlarının ortalaması alınarak **uçuş bazında** ("bu uçuş gerçek mi, spoofed mı?") elde edilen ROC-AUC skorudur.
> * `Dummy (Most Frequent)` modeli hiçbir gerçek dinamik öğrenmeden **%65.65 Accuracy** alırken `F1 = 0.000` vermiştir.

![PR ve ROC Eğrileri](figures_real/02_real_pr_roc_curves.png)

![Model Karşılaştırması](figures_real/03_real_model_comparison.png)

---

## 3. Hata Matrisleri (Confusion Matrix)

En iyi denetimli model (**Random Forest**), en iyi denetimsiz model (**Local Outlier Factor**) ve doğrusal baseline (**Logistic Regression**):

![Confusion Matrices](figures_real/04_real_confusion_matrices.png)

---

## 4. Spoofing Zorluk Seviyesine Göre Yakalama Oranı (Baseline → Hard)

Gerçek dünyada basit anomaliler kolay yakalanırken, fiziksel kısıtlara uyan `medium` ve `hard` spoofing senaryoları modelleri zorlar:

| Zorluk Seviyesi   |   Test 1Hz Örnek |   Random Forest Recall |   Local Outlier Factor Recall |   Logistic Regression Recall |
|:------------------|-----------------:|-----------------------:|------------------------------:|-----------------------------:|
| baseline          |              430 |                 0.793  |                        0.3209 |                       0.4977 |
| easy              |              136 |                 1      |                        1      |                       0.9926 |
| geometry          |              139 |                 0.9712 |                        0.6331 |                       0.0504 |
| medium            |              135 |                 0.0222 |                        0.0222 |                       1      |
| hard              |              104 |                 0.9904 |                        0.8365 |                       0.9712 |

![Zorluk Seviyesi Recall](figures_real/06_real_tier_recall.png)

---

## 5. Açıklanabilirlik — En Önemli Kinematik Özellikler

En iyi modelin (**Random Forest**) kararlarında en kritik ilk 10 fiziksel/kinematik özellik:

| Feature                    |   Importance |    Std |
|:---------------------------|-------------:|-------:|
| speed_err_roll_mean_5s     |       0.1806 | 0.0058 |
| speed_gps_consistency_err  |       0.03   | 0.0029 |
| ground_speed_roll_std_5s   |       0.0231 | 0.0014 |
| ground_speed               |       0.0183 | 0.0009 |
| accel_roll_std_5s          |       0.0134 | 0.0007 |
| vspeed_err_roll_mean_5s    |       0.0134 | 0.0017 |
| haversine_speed_ms         |       0.0129 | 0.001  |
| abs_turn_rate_roll_mean_5s |       0.0038 | 0.0005 |
| height                     |       0.0031 | 0.0005 |
| horiz_accel_ms2            |       0.0022 | 0.0005 |

![Feature Importance](figures_real/05_real_feature_importance.png)

---

## 6. Simülasyon vs. Gerçek İHA Verisi: Ne Fark Gördük?

1. **Skorlar Gerçekçileşti ve Overfitting Görünür Oldu:** Sentetik veride 0.99+ çıkan skorlar, gerçek DJI uçuşlarının gürültüsü, farklı drone ağırlıkları (Mavic vs. Matrice 600) ve rüzgar manevraları nedeniyle daha zorlu ve gerçekçi bir dağılıma oturdu (`Random Forest` F1 = `0.8573`, PR-AUC = `0.9910`, Flight ROC-AUC = `1.0000`).
2. **Denetimsiz Modellerin Gerçek Hayattaki Zorluğu:** Yalnızca gerçek DJI uçuşlarıyla eğitilen `Local Outlier Factor` (PR-AUC = `0.7208`, Flight ROC-AUC = `1.0000`) tekil saniye bazında yanlış alarmlar üretebilse de **uçuş bazlı skor ortalamasında** çok daha kararlı sonuç verebilmektedir.
3. **Fiziksel Çapraz Kontrol & Zaman Penceresi Şart:** Ham hız yerine `speed_gps_consistency_err`, `vspeed_height_consistency_err`, `course_vs_bearing_err` ve 5 saniyelik hareketli standart sapmalar gerçek veride en güçlü ayırt edici sinyallerdir.
