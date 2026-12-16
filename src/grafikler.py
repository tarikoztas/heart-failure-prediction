"""Rapor ve arayüzde kullanılan grafikleri çizer."""

import matplotlib

# Grafikler ekrana değil dosyaya çizilir; "Agg" pencere açmadan çalışmayı sağlar.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from src.ayarlar import GRAFIK_KLASORU, HEDEF

MAVI, TURUNCU, GRI = "#257de0", "#f47230", "#c9c9c9"
# Her model bütün grafiklerde aynı renk ve çizgi biçimiyle gösterilir.
MODEL_STILLERI = {
    "Lojistik Regresyon": ("#257de0", "-"),
    "KNN": ("#f47230", "--"),
    "Karar Ağacı": ("#00b894", "-."),
    "Random Forest": ("#6a4ce2", "-"),
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": "#e6e6e6",
})


def _kaydet(sekil, dosya_adi):
    """Şekli grafik klasörüne kaydeder ve bellekten siler."""
    GRAFIK_KLASORU.mkdir(parents=True, exist_ok=True)
    sekil.tight_layout()
    sekil.savefig(GRAFIK_KLASORU / dosya_adi, dpi=140)
    plt.close(sekil)


def hedef_dagilimi_ciz(ham_veri):
    """Hasta ve normal kayıt sayılarını gösterir."""
    sayilar = ham_veri[HEDEF].value_counts().sort_index()
    sekil, eksen = plt.subplots(figsize=(6, 4))
    cubuklar = eksen.bar(["Normal (0)", "Kalp hastalığı (1)"], sayilar, color=MAVI, width=0.5)
    eksen.bar_label(cubuklar, padding=3)
    eksen.set(title="Hedef değişkenin dağılımı", ylabel="Kayıt sayısı", ylim=(0, sayilar.max() * 1.12))
    _kaydet(sekil, "hedef_dagilimi.png")


def kolesterol_dagilimi_ciz(ham_veri):
    """Kolesterol dağılımını, ölçülmemiş (0) kayıtları ayrı renkte göstererek çizer."""
    kolesterol = ham_veri["Cholesterol"]
    sifir_sayisi = int((kolesterol == 0).sum())
    araliklar = np.arange(0, 621, 20)
    sekil, eksen = plt.subplots(figsize=(8, 4.2))
    eksen.hist(kolesterol[kolesterol > 0], bins=araliklar, color=MAVI, edgecolor="white", label="Ölçülmüş")
    eksen.hist(kolesterol[kolesterol == 0], bins=araliklar, color=TURUNCU, edgecolor="white",
               label="0 yazılmış (ölçülmemiş)")
    eksen.annotate(f"{sifir_sayisi} kayıt", (20, sifir_sayisi), xytext=(6, -10), textcoords="offset points")
    eksen.set(title="Kolesterol dağılımı (ham veri)", xlabel="Kolesterol (mg/dL)", ylabel="Kayıt sayısı")
    eksen.grid(axis="y")
    eksen.legend(frameon=False)
    _kaydet(sekil, "kolesterol_dagilimi.png")


def optimizasyon_ciz(tablo):
    """Her modelin optimizasyon öncesi ve sonrası çapraz doğrulama skorunu yan yana gösterir."""
    konum = np.arange(len(tablo))
    sekil, eksen = plt.subplots(figsize=(8, 4.4))
    for kayma, on_ek, renk, etiket in [(-0.19, "once", GRI, "Öncesi"), (0.19, "sonra", MAVI, "Sonrası")]:
        ortalama, sapma = tablo[f"{on_ek}_ortalama"], tablo[f"{on_ek}_std"]
        eksen.bar(konum + kayma, ortalama, width=0.36, yerr=sapma, color=renk, label=etiket,
                  error_kw={"ecolor": "#555555", "capsize": 3, "elinewidth": 1})
        for x, deger in zip(konum + kayma, ortalama):
            eksen.text(x, 0.03, f"{deger:.3f}", ha="center", color="white" if renk == MAVI else "black")
    eksen.set_xticks(konum, tablo["model"])
    eksen.set(title="Optimizasyon öncesi ve sonrası (5 kat ortalaması)", ylabel="ROC-AUC", ylim=(0, 1.12))
    eksen.grid(axis="y")
    eksen.legend(frameon=False, ncols=2, loc="upper right")
    _kaydet(sekil, "optimizasyon.png")


def esik_egrisi_ciz(tablo, secilen_esik):
    """Eşik değiştikçe recall, precision ve F2 skorunun nasıl değiştiğini gösterir."""
    sekil, eksen = plt.subplots(figsize=(8, 4.4))
    for sutun, etiket, renk, cizgi in [
        ("recall", "Recall", MAVI, "-"),
        ("precision", "Precision", TURUNCU, "--"),
        ("f2", "F2", "#00b894", "-."),
    ]:
        eksen.plot(tablo["esik"], tablo[sutun], color=renk, linestyle=cizgi, linewidth=2, label=etiket)
    eksen.axvline(secilen_esik, color="#555555", linewidth=1)
    metin = f"Seçilen eşik: {secilen_esik:.2f}".replace(".", ",")
    eksen.annotate(metin, (secilen_esik, 0.42), xytext=(6, 0), textcoords="offset points")
    eksen.set(title="Karar eşiğinin etkisi (eğitim seti, çapraz doğrulama)", xlabel="Karar eşiği",
              ylabel="Skor", ylim=(0.4, 1.02))
    eksen.grid()
    eksen.legend(frameon=False, loc="lower center")
    _kaydet(sekil, "esik_egrisi.png")


def roc_egrileri_ciz(y_test, olasiliklar):
    """Dört modelin test setindeki ROC eğrilerini aynı eksende gösterir."""
    sekil, eksen = plt.subplots(figsize=(6.4, 5.6))
    for ad, olasilik in olasiliklar.items():
        yanlis_pozitif_orani, dogru_pozitif_orani, _ = roc_curve(y_test, olasilik)
        renk, cizgi = MODEL_STILLERI[ad]
        eksen.plot(yanlis_pozitif_orani, dogru_pozitif_orani, color=renk, linestyle=cizgi, linewidth=2,
                   label=f"{ad} ({roc_auc_score(y_test, olasilik):.3f})")
    eksen.plot([0, 1], [0, 1], color=GRI, linewidth=1, label="Rastgele tahmin (0.500)")
    eksen.set(title="ROC eğrileri (test seti)", xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı (recall)")
    eksen.grid()
    eksen.legend(frameon=False, loc="lower right", title="Model (ROC-AUC)")
    _kaydet(sekil, "roc_egrileri.png")


def karisiklik_matrisleri_ciz(tablo, basliklar, dosya_adi):
    """Tablodaki her satır için bir karışıklık matrisi çizer (iki sütunlu düzen)."""
    satir_sayisi = (len(tablo) + 1) // 2
    sekil, eksenler = plt.subplots(satir_sayisi, 2, figsize=(8.4, 3.7 * satir_sayisi))
    for eksen, baslik, (_, satir) in zip(eksenler.flat, basliklar, tablo.iterrows()):
        matris = np.array([
            [satir["dogru_negatif"], satir["yanlis_pozitif"]],
            [satir["yanlis_negatif"], satir["dogru_pozitif"]],
        ], dtype=int)
        eksen.imshow(matris, cmap="Blues", vmin=0, vmax=matris.sum() * 0.7)
        for (i, j), sayi in np.ndenumerate(matris):
            eksen.text(j, i, sayi, ha="center", va="center", fontsize=16,
                       color="white" if sayi > matris.sum() * 0.4 else "black")
        eksen.set_xticks([0, 1], ["Normal", "Hasta"])
        eksen.set_yticks([0, 1], ["Normal", "Hasta"])
        eksen.set(xlabel="Tahmin", ylabel="Gerçek")
        eksen.set_title(baslik, fontsize=12)
        eksen.spines[:].set_visible(False)
    _kaydet(sekil, dosya_adi)


def onem_ciz(tablo, model_adi):
    """Final modelde her özelliğin permutation importance değerini gösterir."""
    sirali = tablo.sort_values("onem")
    sekil, eksen = plt.subplots(figsize=(8, 4.8))
    eksen.barh(sirali["ozellik"], sirali["onem"], xerr=sirali["std"], color=MAVI, height=0.6,
               error_kw={"ecolor": "#555555", "capsize": 2, "elinewidth": 1})
    eksen.set(title=f"Özelliklerin önemi ({model_adi}, test seti)",
              xlabel="Sütun karıştırılınca ROC-AUC'deki ortalama düşüş")
    eksen.grid(axis="x")
    _kaydet(sekil, "ozellik_onemi.png")
