"""Projenin ana akışı: ön işleme deneyleri, optimizasyon, final model, eşik ve test değerlendirmesi."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score

from src.aciklama import tipik_saglikli_degerler
from src.ayarlar import (
    KAT_SAYISI,
    MODEL_BILGISI_YOLU,
    MODEL_YOLU,
    OZELLIK_ADLARI,
    RASTGELE_TOHUM,
    SAYISAL_SUTUNLAR,
    SONUC_KLASORU,
)
from src.grafikler import (
    esik_egrisi_ciz,
    hedef_dagilimi_ciz,
    karisiklik_matrisleri_ciz,
    kolesterol_dagilimi_ciz,
    onem_ciz,
    optimizasyon_ciz,
    roc_egrileri_ciz,
)
from src.modeller import ARAMA_UZAYLARI, hat_kur, modelleri_kur
from src.veri import veri_ozeti, veriyi_ayir, veriyi_temizle, veriyi_yukle

# Bütün karşılaştırmalar aynı katlarda yapılır; yoksa fark modelden değil şanstan gelebilir.
KATLAR = StratifiedKFold(KAT_SAYISI, shuffle=True, random_state=RASTGELE_TOHUM)
SADE_ONCELIK_FARKI = 0.005
KOLESTEROL_EKSIK_ESIGI = 0.01
VARSAYILAN_ESIK = 0.50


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
    tablo = pd.DataFrame(satirlar)
    tabloyu_kaydet(tablo.round(4), "optimizasyon.csv", "Optimizasyon öncesi/sonrası (5 katlı ROC-AUC)")
    optimizasyon_ciz(tablo)
    return tablo, hatlar


def esik_sec(hat, X, y):
    """Eğitim setindeki çapraz doğrulama olasılıklarıyla F2 skorunu en yüksek yapan eşiği bulur."""
    # Her kişinin olasılığı, o kişiyi eğitimde görmemiş bir modelden gelir.
    olasiliklar = cross_val_predict(hat, X, y, cv=KATLAR, method="predict_proba", n_jobs=-1)[:, 1]
    satirlar = []
    for esik in np.arange(10, 91) / 100:
        tahmin = olasiliklar >= esik
        satirlar.append({
            "esik": esik,
            "precision": precision_score(y, tahmin),
            "recall": recall_score(y, tahmin),
            "f2": fbeta_score(y, tahmin, beta=2),
        })
    tablo = pd.DataFrame(satirlar)
    # Eşitlikte yüksek eşik seçilir: aynı F2 için daha az yanlış alarm demektir.
    secilen = float(tablo.loc[tablo["f2"] == tablo["f2"].max(), "esik"].max())
    tablo.round(4).to_csv(SONUC_KLASORU / "esik_tablosu.csv", index=False, encoding="utf-8")
    esik_egrisi_ciz(tablo, secilen)
    ozet = tablo[tablo["esik"].isin([secilen, VARSAYILAN_ESIK])].round(4)
    print(f"\n=== Karar eşiği (eğitim seti, çapraz doğrulama) ===\n{ozet.to_string(index=False)}")
    print(f"Seçilen eşik: {secilen:.2f}")
    return secilen


def olcutleri_hesapla(y, olasiliklar, esik):
    """Verilen eşikteki bütün başarı ölçütlerini ve karışıklık matrisi sayılarını döndürür."""
    tahmin = olasiliklar >= esik
    dogru_negatif, yanlis_pozitif, yanlis_negatif, dogru_pozitif = confusion_matrix(y, tahmin).ravel().tolist()
    return {
        "esik": esik,
        "accuracy": round(accuracy_score(y, tahmin), 4),
        "precision": round(precision_score(y, tahmin), 4),
        "recall": round(recall_score(y, tahmin), 4),
        "f1": round(f1_score(y, tahmin), 4),
        "roc_auc": round(roc_auc_score(y, olasiliklar), 4),
        "dogru_negatif": dogru_negatif,
        "yanlis_pozitif": yanlis_pozitif,
        "yanlis_negatif": yanlis_negatif,
        "dogru_pozitif": dogru_pozitif,
    }


def testte_degerlendir(hatlar, final_model, esik, X_test, y_test):
    """Bütün kararlar verildikten sonra test setini açar; tabloları ve grafikleri üretir."""
    olasiliklar = {ad: hat.predict_proba(X_test)[:, 1] for ad, hat in hatlar.items()}
    karsilastirma = pd.DataFrame(
        [{"model": ad, **olcutleri_hesapla(y_test, p, VARSAYILAN_ESIK)} for ad, p in olasiliklar.items()]
    )
    tabloyu_kaydet(karsilastirma, "test_karsilastirma.csv", "Test karşılaştırması (eşik 0,50)")

    final = pd.DataFrame(
        [{"model": final_model, **olcutleri_hesapla(y_test, olasiliklar[final_model], e)}
         for e in [VARSAYILAN_ESIK, esik]]
    )
    tabloyu_kaydet(final, "final_model_test.csv", "Final model: varsayılan ve seçilen eşik (test)")

    roc_egrileri_ciz(y_test, olasiliklar)
    karisiklik_matrisleri_ciz(karsilastirma, karsilastirma["model"], "karisiklik_matrisleri.png")
    karisiklik_matrisleri_ciz(
        final, [f"{final_model}, eşik {e:.2f}".replace(".", ",") for e in final["esik"]], "karisiklik_final.png"
    )

    onem = permutation_importance(
        hatlar[final_model], X_test, y_test, scoring="roc_auc", n_repeats=30,
        random_state=RASTGELE_TOHUM, n_jobs=-1,
    )
    onem_tablosu = pd.DataFrame({
        "ozellik": [OZELLIK_ADLARI[sutun] for sutun in X_test.columns],
        "onem": onem.importances_mean,
        "std": onem.importances_std,
    }).sort_values("onem", ascending=False).round(4)
    tabloyu_kaydet(onem_tablosu, "ozellik_onemi.csv", "Permutation importance (test, ROC-AUC kaybı)")
    onem_ciz(onem_tablosu, final_model)


def modeli_kaydet(hat, ad, esik, on_isleme_ayarlari, parametreler, X, y):
    """Final modeli ve uygulamanın ihtiyaç duyduğu bilgileri models/ klasörüne yazar."""
    MODEL_YOLU.parent.mkdir(exist_ok=True)
    joblib.dump(hat, MODEL_YOLU)
    bilgi = {
        "model": ad,
        "esik": esik,
        "parametreler": json.loads(parametreler),
        "on_isleme": on_isleme_ayarlari,
        "tipik_degerler": tipik_saglikli_degerler(X, y),
        "egitim_araliklari": {s: [float(X[s].min()), float(X[s].max())] for s in SAYISAL_SUTUNLAR},
    }
    MODEL_BILGISI_YOLU.write_text(
        json.dumps(bilgi, ensure_ascii=False, indent=2, default=int) + "\n", encoding="utf-8"
    )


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

    en_iyi = optimizasyon.loc[optimizasyon["sonra_ortalama"].idxmax()]
    final_model = en_iyi["model"]
    print(f"\nFinal model: {final_model}")
    esik = esik_sec(hatlar[final_model], X_egitim, y_egitim)
    modeli_kaydet(
        hatlar[final_model], final_model, esik, on_isleme_ayarlari,
        en_iyi["en_iyi_parametreler"], X_egitim, y_egitim,
    )

    # Model ve eşik kesinleşti; test seti ilk kez burada kullanılır ve sonuç hiçbir kararı değiştirmez.
    testte_degerlendir(hatlar, final_model, esik, X_test, y_test)


if __name__ == "__main__":
    main()
