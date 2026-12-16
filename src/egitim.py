"""Projenin ana akışı: ön işleme deneyleri, optimizasyon, final model, eşik ve test değerlendirmesi."""

import json

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from src.ayarlar import KAT_SAYISI, RASTGELE_TOHUM, SONUC_KLASORU
from src.grafikler import hedef_dagilimi_ciz, kolesterol_dagilimi_ciz, optimizasyon_ciz
from src.modeller import ARAMA_UZAYLARI, hat_kur, modelleri_kur
from src.veri import veri_ozeti, veriyi_ayir, veriyi_temizle, veriyi_yukle

# Bütün karşılaştırmalar aynı katlarda yapılır; yoksa fark modelden değil şanstan gelebilir.
KATLAR = StratifiedKFold(KAT_SAYISI, shuffle=True, random_state=RASTGELE_TOHUM)
SADE_ONCELIK_FARKI = 0.005
KOLESTEROL_EKSIK_ESIGI = 0.01


def tabloyu_kaydet(tablo, dosya_adi, baslik):
    """Tabloyu sonuclar/ klasörüne yazar ve ekrana basar."""
    tablo.to_csv(SONUC_KLASORU / dosya_adi, index=False, encoding="utf-8")
    print(f"\n=== {baslik} ===\n{tablo.to_string(index=False)}")


def capraz_dogrula(hat, X, y):
    """Hattın 5 kattaki ROC-AUC skorlarını döndürür."""
    return cross_val_score(hat, X, y, cv=KATLAR, scoring="roc_auc", n_jobs=-1)


def ortalama_skorlar(X, y, **on_isleme_ayarlari):
    """Varsayılan ayarlı dört modelin çapraz doğrulama ROC-AUC'sini ve bunların ortalamasını hesaplar."""
    skorlar = {
        ad: capraz_dogrula(hat_kur(model, **on_isleme_ayarlari), X, y).mean()
        for ad, model in modelleri_kur().items()
    }
    skorlar["Ortalama"] = sum(skorlar.values()) / len(skorlar)
    return skorlar


def deney_a(X, y):
    """Doldurma ve ölçekleme yöntemlerini karşılaştırır, kurala göre birini seçer."""
    satirlar = []
    for doldurma in ["Medyan", "KNN (k=5)"]:
        for olcekleme in ["StandardScaler", "MinMaxScaler"]:
            skorlar = ortalama_skorlar(X, y, doldurma=doldurma, olcekleme=olcekleme)
            satirlar.append({"doldurma": doldurma, "olcekleme": olcekleme, **skorlar})
    tablo = pd.DataFrame(satirlar)
    tabloyu_kaydet(tablo.round(4), "deney_a.csv", "Deney A: doldurma ve ölçekleme (ROC-AUC)")

    sade = tablo.iloc[0]  # Medyan + StandardScaler
    en_iyi = tablo.loc[tablo["Ortalama"].idxmax()]
    # Fark çok küçükse anlatması ve bakımı daha kolay olan sade yöntem tercih edilir.
    secilen = sade if en_iyi["Ortalama"] - sade["Ortalama"] < SADE_ONCELIK_FARKI else en_iyi
    print(f"Seçilen: {secilen['doldurma']} + {secilen['olcekleme']}")
    return {"doldurma": secilen["doldurma"], "olcekleme": secilen["olcekleme"]}


def deney_b(X, y, on_isleme_ayarlari):
    """'Kolesterol ölçülmemiş' bilgisinin modele katkısını ölçer, eklenip eklenmeyeceğine karar verir."""
    olculmemis = X["Cholesterol"].isna()
    gruplar = pd.DataFrame([
        {"grup": ad, "kayit": int(maske.sum()), "hasta_orani": round(y[maske].mean(), 4)}
        for ad, maske in [("Ölçülmemiş", olculmemis), ("Ölçülmüş", ~olculmemis)]
    ])
    tabloyu_kaydet(gruplar, "deney_b_gruplar.csv", "Deney B: kolesterol grupları (eğitim seti)")

    yok = ortalama_skorlar(X, y, **on_isleme_ayarlari)
    var = ortalama_skorlar(X, y, **on_isleme_ayarlari, kolesterol_eksik=True)
    tablo = pd.DataFrame({"model": list(yok), "sutun_yok": list(yok.values()), "sutun_var": list(var.values())})
    tablo["kazanc"] = tablo["sutun_var"] - tablo["sutun_yok"]
    tabloyu_kaydet(tablo.round(4), "deney_b.csv", "Deney B: KolesterolEksik sütunu (ROC-AUC)")

    eklensin = bool(var["Ortalama"] - yok["Ortalama"] >= KOLESTEROL_EKSIK_ESIGI)
    print(f"KolesterolEksik sütunu final modele {'eklendi' if eklensin else 'eklenmedi'}")
    return eklensin


def optimize_et(X, y, on_isleme_ayarlari):
    """Dört modeli GridSearchCV ile optimize eder; öncesi/sonrası tablosunu ve en iyi hatları döndürür."""
    satirlar, hatlar = [], {}
    for ad, model in modelleri_kur().items():
        hat = hat_kur(model, **on_isleme_ayarlari)
        once = capraz_dogrula(hat, X, y)
        arama = GridSearchCV(hat, ARAMA_UZAYLARI[ad], cv=KATLAR, scoring="roc_auc", n_jobs=-1).fit(X, y)
        en_iyi = arama.best_index_
        satirlar.append({
            "model": ad,
            "once_ortalama": once.mean(),
            "once_std": once.std(),
            "sonra_ortalama": arama.cv_results_["mean_test_score"][en_iyi],
            "sonra_std": arama.cv_results_["std_test_score"][en_iyi],
            "kazanc": arama.best_score_ - once.mean(),
            "en_iyi_parametreler": json.dumps(
                {anahtar.removeprefix("model__"): deger for anahtar, deger in arama.best_params_.items()}
            ),
        })
        # refit=True olduğu için bu hat, en iyi ayarlarla eğitim setinin tamamında eğitilmiş durumdadır.
        hatlar[ad] = arama.best_estimator_
    tablo = pd.DataFrame(satirlar).round(4)
    tabloyu_kaydet(tablo, "optimizasyon.csv", "Optimizasyon öncesi/sonrası (5 katlı ROC-AUC)")
    optimizasyon_ciz(tablo)
    return tablo, hatlar


def main():
    """Bütün adımları sırayla çalıştırır."""
    SONUC_KLASORU.mkdir(exist_ok=True)
    ham_veri = veriyi_yukle()
    tabloyu_kaydet(pd.DataFrame([veri_ozeti(ham_veri)]), "veri_ozeti.csv", "Veri özeti")
    hedef_dagilimi_ciz(ham_veri)
    kolesterol_dagilimi_ciz(ham_veri)

    X_egitim, X_test, y_egitim, y_test = veriyi_ayir(veriyi_temizle(ham_veri))
    print(f"\nEğitim: {len(X_egitim)} kayıt, test: {len(X_test)} kayıt")

    on_isleme_ayarlari = deney_a(X_egitim, y_egitim)
    on_isleme_ayarlari["kolesterol_eksik"] = deney_b(X_egitim, y_egitim, on_isleme_ayarlari)
    optimizasyon, hatlar = optimize_et(X_egitim, y_egitim, on_isleme_ayarlari)


if __name__ == "__main__":
    main()
