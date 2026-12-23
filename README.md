# Kalp Hastalığı Risk Tahmini

11 klinik bilgiden kalp hastalığı olasılığını tahmin eden makine öğrenmesi projesi ve web uygulaması. İstanbul Üniversitesi-Cerrahpaşa, Introduction to Machine Learning dersi dönem projesidir.

> Bu uygulama bir ders projesidir, tıbbi teşhis aracı değildir. Sağlık kararları için hekime başvurun.

![Tahmin sayfası](rapor/gorseller/tahmin.png)

- **Veri seti:** [Heart Failure Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction), 918 kayıt ve 11 özellik
- **Rapor:** [rapor/Proje_Raporu.pdf](rapor/Proje_Raporu.pdf) (düz metin hali: [rapor/Proje_Raporu.md](rapor/Proje_Raporu.md))
- **Modeller:** Lojistik Regresyon, KNN, Karar Ağacı, Random Forest

## Kurulum ve çalıştırma

Python 3.12 veya üstü gerekir.

```bash
git clone https://github.com/tarikoztas/heart-failure-prediction.git
cd heart-failure-prediction
python -m venv .venv
```

Sanal ortamı etkinleştirin:

```bash
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
```

Paketleri kurup uygulamayı başlatın:

```bash
pip install -r requirements.txt
python -m uvicorn app.main:app
```

Ardından tarayıcıda http://127.0.0.1:8000 adresini açın. Eğitilmiş model repoda hazır olduğu için önce eğitim yapmak gerekmez.

| İş | Komut |
|---|---|
| Modelleri yeniden eğitmek (birkaç dakika sürebilir) | `python -m src.egitim` |
| Testleri çalıştırmak | `python -m pytest -q` |

## Yöntem

1. Kolesterolü 0 yazılmış 172 kayıt "ölçülmemiş" kabul edildi ve eksik değer olarak işaretlendi.
2. Veri %80 eğitim, %20 test olarak ayrıldı.
3. Sayısal değerler ölçeklendi, eksikler ortancayla dolduruldu, kategoriler one-hot ile çevrildi. Bu adımlar `Pipeline` içinde, yalnızca eğitim verisinden öğrenir.
4. Dört model `GridSearchCV` ve 5 katlı çapraz doğrulamayla optimize edildi.
5. Final model ve karar eşiği yalnızca eğitim setiyle seçildi. Test seti en sonda kullanıldı.

## Sonuçlar

Optimizasyon sütunları eğitim setindeki çapraz doğrulama ROC-AUC'sidir. Test sütunları test setinde, 0,50 eşiğiyle ölçüldü.

| Model | Optimizasyon öncesi | Optimizasyon sonrası | Test ROC-AUC | Test accuracy | Test recall |
|---|---|---|---|---|---|
| Lojistik Regresyon | 0,9221 | 0,9224 | 0,9316 | 0,8750 | 0,8725 |
| KNN | 0,8943 | 0,9227 | 0,9327 | 0,8913 | 0,8922 |
| Karar Ağacı | 0,7838 | 0,9131 | 0,8836 | 0,7935 | 0,8529 |
| **Random Forest (final)** | 0,9260 | 0,9324 | 0,9250 | 0,8533 | 0,8824 |

Final model, çapraz doğrulama skoruna göre seçildi. Testte KNN ve Lojistik Regresyon biraz önde çıktı; fark küçüktür ve seçim test sonucuna bakılarak değiştirilmedi.

Hastaları kaçırmamak daha önemli olduğu için karar eşiği 0,27 olarak belirlendi. Bu eşikle testte recall 0,9510 oldu: kaçırılan hasta 12'den 5'e indi, yanlış alarm ise 15'ten 29'a çıktı.

## Klasör yapısı

```
app/            FastAPI uygulaması ve arayüz dosyaları (static/)
src/            veri, ön işleme, modeller, eğitim, grafikler, tahmin açıklaması
data/raw/       heart.csv
models/         eğitilmiş final model ve bilgileri
sonuclar/       eğitimin ürettiği tablolar ve grafikler
rapor/          proje raporu ve ekran görüntüleri
tests/          otomatik testler
```

## Sınırlılıklar

Veri küçüktür, kadın kayıtları azdır (193'e karşı 725) ve kayıtların %18,7'sinde kolesterol ölçülmemiştir. Ayrıntılar raporun 10. bölümündedir.
