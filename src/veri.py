"""Veriyi okur, doğrular, sahte sıfırları eksik değere çevirir ve eğitim/test olarak ayırır."""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.ayarlar import (
    HEDEF,
    OZELLIKLER,
    RASTGELE_TOHUM,
    SAHTE_SIFIR_SUTUNLARI,
    TEST_ORANI,
    VERI_YOLU,
)


def veriyi_yukle(yol=VERI_YOLU):
    """CSV dosyasını okur; beklenen sütunlar yoksa anlaşılır bir hata verir."""
    veri = pd.read_csv(yol, encoding="utf-8")
    eksik_sutunlar = set(OZELLIKLER + [HEDEF]) - set(veri.columns)
    if eksik_sutunlar:
        raise ValueError(f"Veri dosyasında eksik sütunlar var: {sorted(eksik_sutunlar)}")
    return veri


def veri_ozeti(ham_veri):
    """Raporda kullanılan temel sayıları ham veriden çıkarır."""
    return {
        "satir": len(ham_veri),
        "sutun": ham_veri.shape[1],
        "hasta": int((ham_veri[HEDEF] == 1).sum()),
        "normal": int((ham_veri[HEDEF] == 0).sum()),
        "bos_deger": int(ham_veri.isna().sum().sum()),
        "tekrar_eden_satir": int(ham_veri.duplicated().sum()),
        "kolesterol_sifir": int((ham_veri["Cholesterol"] == 0).sum()),
        "kolesterol_sifir_yuzde": round(100 * float((ham_veri["Cholesterol"] == 0).mean()), 1),
        "tansiyon_sifir": int((ham_veri["RestingBP"] == 0).sum()),
        "oldpeak_negatif": int((ham_veri["Oldpeak"] < 0).sum()),
        "erkek": int((ham_veri["Sex"] == "M").sum()),
        "kadin": int((ham_veri["Sex"] == "F").sum()),
    }


def veriyi_temizle(veri):
    """Kolesterol ve tansiyondaki 0 değerlerini eksik (NaN) olarak işaretler."""
    temiz = veri.copy()
    # Veriden bir şey öğrenilmediği (ortalama, medyan yok) için ayırmadan önce yapılması sızıntı değildir.
    for sutun in SAHTE_SIFIR_SUTUNLARI:
        temiz[sutun] = temiz[sutun].mask(temiz[sutun] == 0)
    return temiz


def veriyi_ayir(veri):
    """Veriyi, hasta oranını koruyarak %80 eğitim ve %20 test olarak ayırır."""
    return train_test_split(
        veri[OZELLIKLER],
        veri[HEDEF],
        test_size=TEST_ORANI,
        stratify=veri[HEDEF],
        random_state=RASTGELE_TOHUM,
    )
