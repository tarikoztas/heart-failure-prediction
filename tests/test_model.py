"""Modelin kaydedilip geri yüklenmesinin testi."""

import joblib
import numpy as np

from src.modeller import hat_kur, modelleri_kur
from src.veri import veriyi_ayir, veriyi_temizle, veriyi_yukle


def test_kaydedilen_model_ayni_olasiligi_verir(tmp_path):
    """Diske yazılıp geri okunan model, aynı kişilere aynı olasılığı vermeli."""
    X_egitim, X_test, y_egitim, _ = veriyi_ayir(veriyi_temizle(veriyi_yukle()))
    hat = hat_kur(modelleri_kur()["Random Forest"]).fit(X_egitim, y_egitim)
    joblib.dump(hat, tmp_path / "model.joblib")
    yuklenen = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_allclose(yuklenen.predict_proba(X_test), hat.predict_proba(X_test))
