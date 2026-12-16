"""Veri temizliği ve eğitim/test ayrımının testleri."""

from src.veri import veriyi_ayir, veriyi_temizle, veriyi_yukle


def test_temizlikten_sonra_sahte_sifir_kalmaz():
    """Kolesterol ve tansiyondaki sıfırlar eksik değere dönüşmeli."""
    temiz = veriyi_temizle(veriyi_yukle())
    assert (temiz["Cholesterol"] == 0).sum() == 0
    assert (temiz["RestingBP"] == 0).sum() == 0
    assert temiz["Cholesterol"].isna().sum() == 172
    assert temiz["RestingBP"].isna().sum() == 1


def test_ayrim_boyutlari_ve_sinif_oranlari():
    """Eğitim 734, test 184 kayıt olmalı; hasta oranları birbirine yakın kalmalı."""
    X_egitim, X_test, y_egitim, y_test = veriyi_ayir(veriyi_temizle(veriyi_yukle()))
    assert len(X_egitim) == 734
    assert len(X_test) == 184
    assert abs(y_egitim.mean() - y_test.mean()) < 0.01
