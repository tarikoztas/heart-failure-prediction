# Kalp Hastalığı Risk Tahmini

| | |
|---|---|
| **Üniversite** | İstanbul Üniversitesi-Cerrahpaşa |
| **Ders** | Introduction to Machine Learning, dönem projesi |
| **Hazırlayan** | Tarık Öztaş |
| **Öğrenci numarası** | [ÖĞRENCİ NO] |
| **Tarih** | Aralık 2026 |
| **Kaynak kod** | https://github.com/tarikoztas/heart-failure-prediction |
| **Veri seti** | https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction |

## 1. Özet

Bu projede bir kişinin 11 klinik bilgisinden kalp hastalığı olup olmadığını tahmin eden bir sistem geliştirildi. Kaggle'daki 918 kayıtlık veri setiyle Lojistik Regresyon, KNN, Karar Ağacı ve Random Forest modelleri eğitildi, ayarları `GridSearchCV` ile optimize edildi ve sonuçları karşılaştırıldı.

Çapraz doğrulamada en yüksek ROC-AUC'yi (0,9324) alan Random Forest, final model olarak seçildi. Hastaları kaçırmamak daha önemli olduğu için karar eşiği 0,50 yerine 0,27 olarak belirlendi. Final model bu eşikle test setindeki 102 hastanın 97'sini yakaladı (recall 0,9510); buna karşılık 82 sağlıklı kişinin 29'una yanlış alarm verdi.

Testte KNN ve Lojistik Regresyon, Random Forest'ın biraz önünde yer aldı. Aradaki fark küçüktür ve model seçimi test sonucuna göre değiştirilmedi. Final model, FastAPI ile yazılmış üç sayfalık bir web uygulamasında çalışmaktadır.

## 2. Problem tanımı

- **Tür:** ikili sınıflandırma (1 = kalp hastalığı, 0 = normal)
- **Tematik alan:** sağlık
- **Girdi:** yaş, cinsiyet, göğüs ağrısı tipi, tansiyon, kolesterol, açlık kan şekeri, EKG ve egzersiz testi bulguları
- **Çıktı:** kalp hastalığı olasılığı ve "Yüksek risk" ya da "Düşük risk" sonucu

İki tür hata vardır ve ağırlıkları aynı değildir. Sağlıklı birine "yüksek risk" demek (yanlış pozitif) gereksiz bir kontrole yol açar. Hasta birine "düşük risk" demek (yanlış negatif) ise hastalığın gözden kaçması anlamına gelir. Bu yüzden değerlendirmede recall'a özellikle bakıldı ve karar eşiği buna göre seçildi.

## 3. Veri seti

**Heart Failure Prediction Dataset** (fedesoriano), Kaggle'da yayımlanan ve beş farklı kalp veri setinin birleştirilmesiyle oluşturulan bir settir.

**Seçilme nedenleri:** Problem anlaşılır ve gerçek bir ihtiyaca karşılık geliyor. Sayısal ve kategorik sütunlar birlikte bulunduğu için ön işlemenin farklı adımlarını uygulamaya elverişli. Ayrıca ilk bakışta eksiksiz görünmesine rağmen içinde gizli eksik değerler var; bu da ön işlemeyi gerçek bir probleme dönüştürüyor.

| Kontrol | Sonuç |
|---|---|
| Boyut | 918 satır, 12 sütun (11 özellik, 1 hedef) |
| Hedef dağılımı | 508 hasta, 410 normal |
| Boş değer (NaN) | 0 |
| Tekrar eden satır | 0 |
| Kolesterolü 0 olan kayıt | 172 (%18,7) |
| Tansiyonu 0 olan kayıt | 1 |
| Oldpeak değeri negatif olan kayıt | 13 |
| Cinsiyet | 725 erkek, 193 kadın |

![Hedef değişkenin dağılımı](../sonuclar/grafikler/hedef_dagilimi.png)

Sınıflar birbirine yakın büyüklükte olduğu için ek bir örnekleme yöntemi kullanılmadı.

| Sütun | Anlamı | Tür |
|---|---|---|
| Age | Yaş | sayısal |
| Sex | Cinsiyet (M, F) | kategorik |
| ChestPainType | Göğüs ağrısı tipi (TA, ATA, NAP, ASY) | kategorik |
| RestingBP | Dinlenme tansiyonu (mm Hg) | sayısal |
| Cholesterol | Serum kolesterolü (mg/dL) | sayısal |
| FastingBS | Açlık kan şekeri 120 mg/dL üstünde mi (0, 1) | ikili |
| RestingECG | Dinlenme EKG'si (Normal, ST, LVH) | kategorik |
| MaxHR | Ulaşılan en yüksek nabız | sayısal |
| ExerciseAngina | Egzersizle gelen göğüs ağrısı (Y, N) | kategorik |
| Oldpeak | Egzersizle oluşan ST çökmesi | sayısal |
| ST_Slope | ST segmentinin eğimi (Up, Flat, Down) | kategorik |
| HeartDisease | Hedef | 0 / 1 |

## 4. Veri ön işleme

### 4.1 Gizli eksik değerler

Veri setinde hiç boş hücre yok, fakat 172 kişinin kolesterolü 0 yazılmış. Canlı bir insanın kolesterolü 0 olamaz; bu değer "ölçülmemiş" demektir.

![Kolesterol dağılımı](../sonuclar/grafikler/kolesterol_dagilimi.png)

Bu sıfırlar olduğu gibi bırakılsaydı model, 0'ı çok düşük bir kolesterol sanacaktı. Ölçekleme de sorunu çözmez; yalnızca sayıların aralığını değiştirir, yanlış değer yine en düşük değer olarak kalır. Satırları silmek ise verinin yaklaşık beşte birini kaybettirirdi. Bu nedenle kolesterol ve tansiyondaki 0 değerleri önce eksik (`NaN`) olarak işaretlendi, sonra dolduruldu.

Oldpeak sütunundaki negatif değerlere dokunulmadı, çünkü ST yükselmesine karşılık gelirler ve tıbben mümkündürler.

### 4.2 Adımlar ve veri sızıntısının önlenmesi

1. Kolesterol ve tansiyondaki 0 değerleri `NaN` yapıldı. Bu adım veriden bir şey öğrenmediği için ayırmadan önce uygulanabilir.
2. Veri, hasta oranı korunarak %80 eğitim (734 kayıt) ve %20 test (184 kayıt) olarak ayrıldı.
3. Sayısal sütunlar ölçeklendi, ardından eksikler dolduruldu. Önce ölçekleme yapılmasının nedeni, KNN ile doldurmanın kayıtlar arası uzaklığa bakmasıdır: ölçeklenmemiş veride büyük sayılı sütunlar uzaklığı tek başına belirler.
4. Kategorik sütunlar one-hot yöntemiyle 0/1 sütunlarına çevrildi.
5. Zaten 0/1 olan `FastingBS` olduğu gibi bırakıldı.

Ortanca, ölçek ve kategori listesi gibi veriden öğrenilen her şey scikit-learn `Pipeline` içindedir. Böylece bu değerler yalnızca eğitim verisinden, çapraz doğrulamada ise yalnızca ilgili katın eğitim kısmından öğrenilir. Test verisinin eğitime bilgi sızdırması bu şekilde önlenir.

### 4.3 Deney A: doldurma ve ölçekleme yöntemi

Varsayılan ayarlı dört model, eğitim setinde 5 katlı çapraz doğrulamayla denendi. Değerler ROC-AUC ortalamasıdır.

| Doldurma | Ölçekleme | Lojistik Regresyon | KNN | Karar Ağacı | Random Forest | Ortalama |
|---|---|---|---|---|---|---|
| Medyan | StandardScaler | 0,9221 | 0,8943 | 0,7838 | 0,9260 | **0,8815** |
| Medyan | MinMaxScaler | 0,9227 | 0,8894 | 0,7865 | 0,9259 | 0,8812 |
| KNN (k=5) | StandardScaler | 0,9220 | 0,8946 | 0,7859 | 0,9221 | 0,8811 |
| KNN (k=5) | MinMaxScaler | 0,9227 | 0,8889 | 0,7871 | 0,9235 | 0,8806 |

**Karar:** Dört seçeneğin ortalaması neredeyse aynıdır. En yüksek ortalamayı alan ve aynı zamanda en sade olan **medyan + StandardScaler** kullanıldı.

### 4.4 Deney B: "kolesterol ölçülmemiş" bilgisi

Kolesterolün ölçülmemiş olması kendi başına bir bilgi taşıyor mu? Eğitim setinde iki grubun hasta oranı çok farklıdır:

| Grup | Kayıt | Hasta oranı |
|---|---|---|
| Kolesterolü ölçülmemiş | 129 | 0,8992 |
| Kolesterolü ölçülmüş | 605 | 0,4793 |

Bu bilgi 0/1 değerli bir sütun olarak eklenince çapraz doğrulama ROC-AUC'si şöyle değişti:

| Model | Sütun yok | Sütun var | Kazanç |
|---|---|---|---|
| Lojistik Regresyon | 0,9221 | 0,9277 | 0,0056 |
| KNN | 0,8943 | 0,8964 | 0,0021 |
| Karar Ağacı | 0,7838 | 0,8042 | 0,0205 |
| Random Forest | 0,9260 | 0,9269 | 0,0009 |
| **Ortalama** | 0,8815 | 0,8888 | **0,0073** |

**Karar:** Baştan konulan kurala göre ortalama kazanç 0,01'in altında kaldığı için sütun modele **eklenmedi**.

**Yorum:** Hasta oranındaki büyük fark, kolesterolü ölçmemenin hasta ettiği anlamına gelmez. Veri beş kaynaktan birleştirildiği için olası açıklama şudur: kolesterolü kaydetmeyen kaynaklarda hasta oranı da yüksekti, yani sütun hastalığı değil kaydın geldiği yeri gösteriyor. Dosyada kaynak bilgisi bulunmadığından bu kesin olarak doğrulanamaz. Sütun modele eklenseydi, uygulamada kolesterolünü bilmeyen birinin riski yalnızca bu yüzden yükselebilirdi.

## 5. Modeller

| Model | Nasıl karar verir? |
|---|---|
| Lojistik Regresyon | Her özelliğe bir ağırlık verir, toplar ve sonucu 0-1 arası olasılığa çevirir. |
| KNN | Kişiye en çok benzeyen k kaydı bulur ve onların hasta oranına bakar. |
| Karar Ağacı | Art arda evet/hayır soruları sorarak kişiyi bir gruba yerleştirir. |
| Random Forest | Verinin farklı örnekleriyle çok sayıda ağaç kurar ve olasılıklarının ortalamasını alır. |

Bu dört model farklı düşünme biçimlerini temsil eder: doğrusal, benzerlik temelli, kural temelli ve topluluk yöntemi. Uzaklık veya ağırlık kullanan KNN ve Lojistik Regresyon ölçeklemeye duyarlıdır; ağaç temelli modeller pratikte değildir.

## 6. Hiperparametre optimizasyonu

Ayarlar `GridSearchCV` ile arandı: listedeki bütün birleşimler, sınıf oranını koruyan 5 katlı çapraz doğrulamayla denendi ve ROC-AUC'si en yüksek olan seçildi.

| Model | Denenen ayarlar |
|---|---|
| Lojistik Regresyon | `C`: 0.01, 0.03, 0.1, 0.3, 1, 3, 10; `class_weight`: None, balanced |
| KNN | `n_neighbors`: 3, 5, 7, 9, 11, 15, 21, 31, 41; `weights`: uniform, distance; `p`: 1, 2 |
| Karar Ağacı | `max_depth`: 2, 3, 4, 5, 6, 8, None; `min_samples_leaf`: 1, 5, 10, 20; `criterion`: gini, entropy |
| Random Forest | `n_estimators`: 200, 400; `max_depth`: 4, 6, 8, None; `min_samples_leaf`: 1, 2, 4; `max_features`: sqrt, 0.5 |

Optimizasyon öncesi ve sonrası, aynı katlarda ölçülen ROC-AUC (ortalama ± standart sapma):

| Model | Öncesi | Sonrası | Kazanç | En iyi ayarlar |
|---|---|---|---|---|
| Lojistik Regresyon | 0,9221 ± 0,0345 | 0,9224 ± 0,0339 | 0,0003 | `C=1`, `class_weight=balanced` |
| KNN | 0,8943 ± 0,0382 | 0,9227 ± 0,0332 | 0,0285 | `n_neighbors=31`, `p=1`, `weights=uniform` |
| Karar Ağacı | 0,7838 ± 0,0566 | 0,9131 ± 0,0244 | 0,1294 | `criterion=gini`, `max_depth=5`, `min_samples_leaf=20` |
| Random Forest | 0,9260 ± 0,0249 | 0,9324 ± 0,0257 | 0,0064 | `max_depth=8`, `max_features=sqrt`, `min_samples_leaf=4`, `n_estimators=400` |

![Optimizasyon öncesi ve sonrası](../sonuclar/grafikler/optimizasyon.png)

- **En çok Karar Ağacı kazandı.** Sınırsız bırakılan ağaç, eğitim verisini ezberleyene kadar büyür. Derinliği 5 ile sınırlamak ve her yaprakta en az 20 kişi istemek ezberi azalttı.
- **KNN** de belirgin biçimde gelişti. 5 yerine 31 komşuya bakmak, tek tek kayıtlardaki rastlantıların etkisini azalttı.
- **Lojistik Regresyon** neredeyse hiç değişmedi; varsayılan ayarı zaten uygundu.
- **Random Forest**, çok sayıda ağacın ortalamasını aldığı için baştan ezbere daha dayanıklıydı ve az kazandı.

En iyi ayarlar bu katlardaki skora bakılarak seçildiği için "sonrası" değerleri biraz iyimser olabilir. Tarafsız ölçüm, 8. bölümdeki test sonucudur.

## 7. Final model ve karar eşiği

**Final model:** Çapraz doğrulama ROC-AUC'si en yüksek olan Random Forest seçildi (0,9324). İkinci sıradaki KNN'in skoru 0,9227'dir. Aradaki fark, katlar arası standart sapmadan (0,0257) küçüktür; yani Random Forest'ın kesin olarak daha iyi olduğu söylenemez. Seçim, baştan konulan kurala göre yapıldı.

**Eşik:** Model bir olasılık üretir; bunun hangi değerden sonra "yüksek risk" sayılacağını eşik belirler. 0,10 ile 0,90 arasındaki eşikler 0,01 adımla, yalnızca eğitim setinin çapraz doğrulama olasılıklarıyla denendi. Recall'a precision'dan daha çok ağırlık veren **F2 skorunu** en yüksek yapan eşik **0,27** oldu.

| Eğitim seti, çapraz doğrulama | Precision | Recall | F2 |
|---|---|---|---|
| Eşik 0,50 | 0,8501 | 0,8941 | 0,8849 |
| **Eşik 0,27** | 0,7861 | 0,9778 | 0,9324 |

Seçilen eşikteki F2 değeri ile modelin ROC-AUC'sinin aynı görünmesi (0,9324) rastlantıdır; ikisi farklı ölçütlerdir.

![Karar eşiğinin etkisi](../sonuclar/grafikler/esik_egrisi.png)

Model ve eşik bu noktada kesinleşti. Test seti ancak bundan sonra kullanıldı.

## 8. Test sonuçları ve yorum

### 8.1 Dört modelin karşılaştırması (eşik 0,50)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Lojistik Regresyon | 0,8750 | 0,8990 | 0,8725 | 0,8856 | 0,9316 |
| KNN | 0,8913 | 0,9100 | 0,8922 | 0,9010 | 0,9327 |
| Karar Ağacı | 0,7935 | 0,7909 | 0,8529 | 0,8208 | 0,8836 |
| Random Forest (final) | 0,8533 | 0,8571 | 0,8824 | 0,8696 | 0,9250 |

![ROC eğrileri](../sonuclar/grafikler/roc_egrileri.png)

![Karışıklık matrisleri](../sonuclar/grafikler/karisiklik_matrisleri.png)

**Final model testte birinci değil.** KNN bütün ölçütlerde, Lojistik Regresyon ise recall dışındaki ölçütlerde Random Forest'ın önünde. Buna rağmen final model değiştirilmedi. Teste bakarak model seçilseydi test seti seçimin bir parçası olur ve tarafsız bir ölçü olma özelliğini kaybederdi; raporlanan başarı da olduğundan iyi görünebilirdi.

**Farklar ne kadar önemli?** Test setinde 184 kişi var; tek bir kişinin doğru ya da yanlış tahmin edilmesi accuracy'yi yaklaşık 0,5 puan oynatır. KNN, Random Forest'tan yalnızca 7 kişi fazla doğru bildi (164'e karşı 157). Bu büyüklükte bir fark başka bir bölünmede tersine dönebilir; çapraz doğrulamada sıralama zaten farklıydı. İlk üç model için en doğru ifade, başarılarının birbirine yakın olduğudur.

**Karar Ağacı** testte geride kaldı (0,8836); çapraz doğrulamadaki skoru 0,9131'di. Tek bir ağaç, verideki küçük değişikliklerden daha çok etkilenir.

### 8.2 Seçilen eşiğin etkisi

| Random Forest, test seti | Accuracy | Precision | Recall | F1 | Kaçırılan hasta | Yanlış alarm |
|---|---|---|---|---|---|---|
| Eşik 0,50 | 0,8533 | 0,8571 | 0,8824 | 0,8696 | 12 | 15 |
| **Eşik 0,27** | 0,8152 | 0,7698 | 0,9510 | 0,8509 | **5** | **29** |

![Final modelin karışıklık matrisleri](../sonuclar/grafikler/karisiklik_final.png)

Eşik düşürülünce kaçırılan hasta sayısı 12'den 5'e indi; karşılığında yanlış alarm 15'ten 29'a çıktı ve accuracy düştü. Yani 7 hastayı daha yakalamanın bedeli 14 ek yanlış alarm oldu. Bu problemde kaçırılan hasta daha ağır bir hata sayıldığı için bu değiş tokuş bilinçli olarak kabul edildi. Testteki recall (0,9510), eğitim setinde beklenen değerin (0,9778) biraz altında kaldı.

### 8.3 Hangi özellikler önemli?

Permutation importance, bir sütunun değerleri rastgele karıştırıldığında test ROC-AUC'sinin ne kadar düştüğünü ölçer. En önemli beş özellik:

| Özellik | ROC-AUC'deki ortalama düşüş |
|---|---|
| ST eğimi | 0,1212 |
| Göğüs ağrısı tipi | 0,0332 |
| Cinsiyet | 0,0179 |
| ST çökmesi (Oldpeak) | 0,0106 |
| Egzersizle gelen göğüs ağrısı | 0,0079 |

![Özelliklerin önemi](../sonuclar/grafikler/ozellik_onemi.png)

Model en çok egzersiz testindeki ST eğimine dayanıyor. Yaşın önemi ise çok düşük çıktı (0,0007). Bu, yaşın kalp hastalığıyla ilgisiz olduğunu göstermez; birlikte değişen özelliklerden biri karıştırıldığında model aynı bilginin bir kısmını diğerlerinden alabilir.

## 9. Web uygulaması

Uygulama FastAPI ile yazıldı. Arayüz düz HTML, CSS ve JavaScript'tir; internet bağlantısı olmadan yerelde çalışır. Model, sunucu açılırken bir kez yüklenir.

| Yol | İş |
|---|---|
| `GET /` | Tahmin sayfası |
| `GET /karsilastirma` | Model karşılaştırma sayfası |
| `GET /hakkinda` | Veri, yöntem ve sınırlılıklar |
| `POST /api/tahmin` | Tahmin |
| `GET /api/model-bilgisi` | Final model, eşik ve karşılaştırma tabloları |
| `GET /api/saglik` | Uygulama ve model çalışıyor mu |

**Bir tahmin nasıl yapılır?** Tarayıcı formdaki değerleri `/api/tahmin` adresine gönderir. Sunucu önce değerleri denetler; geçersizse 422 koduyla birlikte hangi alanın neden hatalı olduğunu Türkçe olarak döndürür. Değerler geçerliyse eğitimde kullanılan ön işleme hattından geçer, model olasılığı hesaplar ve olasılık eşikle karşılaştırılır. Kolesterol boş bırakılabilir; bu durumda eğitim verisinin ortancası kullanılır ve kullanıcıya söylenir.

![Tahmin sayfası](gorseller/tahmin.png)

**Tahminin açıklaması:** Kişinin her değeri, eğitim setindeki sağlıklı grubun tipik değeriyle (sayısalda ortanca, kategorikte en sık görülen) tek tek değiştirilir ve olasılığın ne kadar oynadığına bakılır. Etkisi en büyük beş değer gösterilir. Bu yöntemin iki sınırı vardır: etkiler toplandığında olasılığı vermez ve sonuçlar neden-sonuç ilişkisi anlamına gelmez.

![Model karşılaştırma sayfası](gorseller/karsilastirma.png)

![Hakkında sayfası](gorseller/hakkinda.png)

Her sayfada uygulamanın bir teşhis aracı olmadığı belirtilir. Temizlik, ayırma, doldurma, model kaydı, uç noktalar ve sayfalar otomatik testlerle denetlenmektedir.

## 10. Sınırlılıklar

- **Veri küçük.** Test setinde 184 kişi var; sonuçlar birkaç kişilik farkla değişebilir.
- **Kadın kayıtları az.** 725 erkeğe karşı 193 kadın var; modelin kadınlardaki başarısı ayrıca ölçülmedi ve daha düşük olabilir.
- **Farklı kaynaklar birleştirilmiş.** Ölçüm koşulları ve hasta profilleri kaynaktan kaynağa değişmiş olabilir.
- **Kayıtların %18,7'sinde kolesterol ölçülmemiş.** Doldurulan değerler gerçek ölçüm değildir.
- **Tek bir eğitim/test ayrımı kullanıldı.** Başka bir ayrımda test skorları farklı çıkabilir.
- **Yanlış alarm oranı yüksektir.** Seçilen eşikte sağlıklı 82 kişiden 29'u yüksek riskli görünmektedir.
- **Teşhis için uygun değildir.** Model klinik ortamda denenmemiştir.

## 11. Sonuç

Dört model aynı koşullarda eğitildi, optimize edildi ve karşılaştırıldı. Optimizasyon en çok Karar Ağacı ve KNN'e yaradı. Çapraz doğrulamaya göre seçilen Random Forest, testte 0,9250 ROC-AUC elde etti; KNN (0,9327) ve Lojistik Regresyon (0,9316) ile arasındaki fark küçüktür.

Projeden üç ders çıktı. Birincisi, boş hücre bulunmaması verinin eksiksiz olduğu anlamına gelmez. İkincisi, güçlü görünen bir işaret (kolesterolün ölçülmemiş olması) hastalığı değil verinin toplanma biçimini yansıtıyor olabilir. Üçüncüsü, karar eşiği hangi hatanın daha ağır olduğuna dair bir tercihtir.

İleride modelin başka bir hastaneden gelen veriyle sınanması ve kadınlarla erkekler için başarının ayrı ayrı incelenmesi yararlı olur.

## 12. Kaynaklar

1. fedesoriano. *Heart Failure Prediction Dataset*. Kaggle, 2021. https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction
2. Janosi, A., Steinbrunn, W., Pfisterer, M., Detrano, R. *Heart Disease*. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/45/heart+disease
3. Pedregosa, F. ve diğerleri. *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825-2830, 2011.
4. Breiman, L. *Random Forests*. Machine Learning, 45, 5-32, 2001.
5. FastAPI belgeleri. https://fastapi.tiangolo.com
