# Makine Öğrenmesi Yol Haritası

## 1. Hangi veri türü için hangi model?

| Veri türü | Başlangıç modeli | Güçlü alternatif | Not |
|---|---|---|---|
| Küçük tablo verisi (<10K satır) | Logistic/Linear Regression | SVM, Random Forest | Ölçekleme + CV şart |
| Orta/büyük tablo verisi | Random Forest | XGBoost / LightGBM / CatBoost | Tablo verisinde çoğunlukla en iyisi gradient boosting |
| Görüntü | Basit CNN | ResNet/EfficientNet (transfer learning), ViT | Az veride transfer learning |
| Metin | TF-IDF + Logistic Regression | BERT tabanlı modeller | Önce basit baseline |
| Zaman serisi | ARIMA / Prophet | LSTM, Temporal Fusion Transformer, LightGBM + lag özellikleri | Zaman bazlı split kullan |
| Etiketsiz veri | K-Means, PCA | DBSCAN, UMAP, Autoencoder | Kümeleme / boyut azaltma |
| Dengesiz sınıflar | Class weight | SMOTE, focus loss, eşik ayarı | Accuracy yerine F1/PR-AUC |

## 2. Model eğitiminde dikkat edilecekler
- **Veri sızıntısı (leakage):** Scaler/imputer yalnızca eğitim kısmında fit edilmeli → `Pipeline` kullan.
- **Doğru bölme:** train/validation/test; sınıflandırmada `stratify`, zaman serisinde kronolojik split.
- **Cross-validation:** Tek bölme yerine K-fold; ortalama ± std raporla.
- **Baseline:** Önce basit model (DummyClassifier, lojistik regresyon).
- **Metrik seçimi:** Dengesiz veride accuracy yanıltır → F1, ROC-AUC, PR-AUC; regresyonda MAE/RMSE/R².
- **Overfitting/underfitting:** Eğitim–doğrulama farkına bak, öğrenme eğrisi çiz.
- **Tekrarlanabilirlik:** `random_state`, sürümleri sabitle.
- **Hiperparametre arama:** GridSearch → RandomizedSearch → Optuna; arama CV içinde (nested CV).
- **Ölçekleme:** SVM, KNN, lojistik, NN için gerekli; ağaç modellerinde gereksiz.

## 3. Önemli hiperparametreler
| Model | Parametreler |
|---|---|
| Logistic Regression | `C`, `penalty`, `class_weight` |
| KNN | `n_neighbors`, `weights`, `metric` |
| SVM | `C`, `kernel`, `gamma` |
| Decision Tree | `max_depth`, `min_samples_leaf`, `ccp_alpha` |
| Random Forest | `n_estimators`, `max_depth`, `max_features`, `min_samples_leaf` |
| XGBoost/LightGBM | `learning_rate`, `n_estimators`, `max_depth`/`num_leaves`, `subsample`, `colsample_bytree`, `reg_lambda`, early stopping |
| Sinir ağı | öğrenme oranı, batch size, katman/nöron sayısı, dropout, weight decay, epoch + early stopping |

## 4. Önerilen öğrenme sırası (8-12 hafta)
1. Python, NumPy, pandas, matplotlib
2. Doğrusal/lojistik regresyon, metrikler, CV
3. Ağaçlar, Random Forest, Gradient Boosting
4. Özellik mühendisliği, eksik veri, kategorik kodlama
5. Hiperparametre optimizasyonu (Optuna)
6. Model yorumlama (SHAP, permutation importance)
7. Sinir ağları (PyTorch), CNN
8. NLP veya zaman serisi
9. Deploy (FastAPI, Docker), MLflow ile deney takibi

## 5. GitHub için proje fikirleri (kolaydan zora)
1. **Model karşılaştırma benchmark'ı** (bu repodaki script): iris/wine/breast_cancer/digits.
2. **Titanic / House Prices (Kaggle):** özellik mühendisliği + model karşılaştırma raporu.
3. **Dengesiz veri:** Credit Card Fraud; SMOTE vs class_weight vs eşik ayarı.
4. **Hiperparametre etkisi:** Her parametrenin skora etkisini grafikle gösteren notebook.
5. **Görüntü sınıflandırma:** CIFAR-10 / Fashion-MNIST; sıfırdan CNN vs transfer learning.
6. **Metin sınıflandırma:** Türkçe haber/duygu analizi; TF-IDF vs BERTurk.
7. **Zaman serisi tahmini:** enerji/hava durumu verisi; ARIMA vs LightGBM vs LSTM.
8. **Model yorumlama:** SHAP ile açıklanabilirlik raporu.
9. **İHA'ya yönelik (klasör adınıza uygun):** VisDrone veri seti ile nesne tespiti (YOLO), hedef/araç sayımı, uçuş telemetrisinden anomali tespiti.
10. **MLOps:** Modeli FastAPI + Docker ile servis et, MLflow ile deneyleri kaydet, GitHub Actions ile test.

## 6. GitHub'ı zenginleştirme ipuçları
- Her proje için: net README (problem, veri, yöntem, sonuç tablosu, grafikler), `requirements.txt`, sabit seed.
- Notebook'ları temiz çıktılarla commit'le; büyük veriyi repoya koyma (indirme scripti yaz).
- Düzenli, küçük commit'ler; `results/` içinde karşılaştırma raporları.
- Her sonuçta "neden bu model daha iyi/kötü?" yorumu yaz — bu, projeyi sıradan tutorial'dan ayırır.
- Blog yazısı/özet döküman (ör. `docs/`) ekle.

## 7. Döküman şablonu (model karşılaştırma)
1. Problem ve veri seti (boyut, sınıf dağılımı, eksik değerler)
2. Ön işleme
3. Modeller ve hiperparametreler
4. Değerlendirme yöntemi (CV, metrikler)
5. Sonuç tablosu + grafikler
6. Yorum: hata analizi, süre/performans dengesi
7. Sonuç ve sonraki adımlar
