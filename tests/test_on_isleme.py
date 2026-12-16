"""Ön işleme hattının eksik değer ve veri sızıntısı testleri."""

import numpy as np
import pytest

from src.modeller import hat_kur, modelleri_kur
from src.on_isleme import on_isleme_kur
from src.veri import veriyi_ayir, veriyi_temizle, veriyi_yukle


@pytest.fixture(scope="module")
def veri():
    """Temizlenmiş ve ayrılmış veriyi bir kez hazırlar."""
    return veriyi_ayir(veriyi_temizle(veriyi_yukle()))


def test_hat_eksik_kolesterolle_tahmin_uretir(veri):
    """Kolesterolü bilinmeyen kişi için de geçerli bir olasılık dönmeli."""
    X_egitim, X_test, y_egitim, _ = veri
    hat = hat_kur(modelleri_kur()["Lojistik Regresyon"]).fit(X_egitim, y_egitim)
    kisi = X_test.iloc[[0]].copy()
    kisi["Cholesterol"] = np.nan
    assert 0 <= hat.predict_proba(kisi)[0, 1] <= 1


def test_doldurma_degeri_yalnizca_egitimden_gelir(veri):
    """Doldurmada kullanılan medyan, eğitim setinin medyanı olmalı; tüm verininki değil."""
    X_egitim = veri[0]
    # Hat önce ölçekleyip sonra doldurur; karşılaştırmak için medyanlar gerçek birimlerine geri çevrilir.
    sayisal_hat = on_isleme_kur().fit(X_egitim).named_transformers_["sayisal"]
    medyanlar = sayisal_hat["olcekle"].inverse_transform([sayisal_hat["doldur"].statistics_])[0]
    assert medyanlar == pytest.approx(X_egitim[sayisal_hat.feature_names_in_].median().to_numpy())
