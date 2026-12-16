"""Web uygulamasının uç nokta testleri."""

import pytest
from fastapi.testclient import TestClient

from app.main import app

ORNEK_KISI = {
    "Age": 54, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 140, "Cholesterol": 239,
    "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 130, "ExerciseAngina": "Y",
    "Oldpeak": 1.5, "ST_Slope": "Flat",
}
TESHIS_UYARISI = (
    "Bu uygulama bir ders projesidir, tıbbi teşhis aracı değildir. Sağlık kararları için hekime başvurun."
)


@pytest.fixture(scope="module")
def istemci():
    """Modeli yüklenmiş test istemcisi."""
    with TestClient(app) as test_istemcisi:
        yield test_istemcisi


def test_gecerli_istek(istemci):
    """Geçerli istek 200 dönmeli; olasılık 0-1 arasında ve sonuç eşikle tutarlı olmalı."""
    yanit = istemci.post("/api/tahmin", json=ORNEK_KISI)
    assert yanit.status_code == 200
    veri = yanit.json()
    assert 0 <= veri["olasilik"] <= 1
    assert veri["sonuc"] == ("Yüksek risk" if veri["olasilik"] >= veri["esik"] else "Düşük risk")
    assert len(veri["etkenler"]) <= 5
    assert veri["uyarilar"] == []


@pytest.mark.parametrize("alan, deger", [
    ("Age", 5), ("Age", "elli"), ("Cholesterol", 0), ("ChestPainType", "XYZ"), ("ST_Slope", None),
])
def test_gecersiz_girdi(istemci, alan, deger):
    """Geçersiz yaş, kolesterol ve bilinmeyen kategori, alan adıyla birlikte 422 dönmeli."""
    yanit = istemci.post("/api/tahmin", json={**ORNEK_KISI, alan: deger})
    assert yanit.status_code == 422
    assert [hata["alan"] for hata in yanit.json()["hatalar"]] == [alan]


def test_bos_kolesterol(istemci):
    """Boş kolesterol kabul edilmeli ve doldurulduğu kullanıcıya söylenmeli."""
    yanit = istemci.post("/api/tahmin", json={**ORNEK_KISI, "Cholesterol": None})
    assert yanit.status_code == 200
    assert any("Kolesterol" in uyari for uyari in yanit.json()["uyarilar"])


def test_egitim_araligi_disi_uyari_verir(istemci):
    """Geçerli ama eğitim verisinde görülmemiş yaşta tahmin yapılmalı ve uyarı dönmeli."""
    yanit = istemci.post("/api/tahmin", json={**ORNEK_KISI, "Age": 95})
    assert yanit.status_code == 200
    assert any("Yaş" in uyari for uyari in yanit.json()["uyarilar"])


@pytest.mark.parametrize("yol", ["/", "/karsilastirma", "/hakkinda"])
def test_sayfalar(istemci, yol):
    """Üç sayfa da açılmalı ve teşhis uyarısını içermeli."""
    yanit = istemci.get(yol)
    assert yanit.status_code == 200
    assert TESHIS_UYARISI in yanit.text


def test_bilgi_uc_noktalari(istemci):
    """Sağlık ve model bilgisi uç noktaları beklenen alanları dönmeli."""
    assert istemci.get("/api/saglik").json()["model_yuklu"] is True
    bilgi = istemci.get("/api/model-bilgisi").json()
    assert len(bilgi["karsilastirma"]) == 4
    assert 0.10 <= bilgi["esik"] <= 0.90
