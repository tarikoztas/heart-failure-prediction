"""Rapor ve arayüzde kullanılan grafikleri çizer."""

import matplotlib

# Grafikler ekrana değil dosyaya çizilir; "Agg" pencere açmadan çalışmayı sağlar.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from src.ayarlar import GRAFIK_KLASORU, HEDEF, OZELLIK_ADLARI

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
