"""Web uygulaması: sayfaları sunar ve tahmin isteklerini yanıtlar."""

import json
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.semalar import TahminIstegi, TahminYaniti
from src.aciklama import deger_metni, etkenleri_hesapla
from src.ayarlar import (
    GIRDI_ARALIKLARI,
    GRAFIK_KLASORU,
    MODEL_BILGISI_YOLU,
    MODEL_YOLU,
    OZELLIK_ADLARI,
    OZELLIKLER,
    SONUC_KLASORU,
    STATIK_KLASORU,
)


def tabloyu_oku(dosya_adi):
    """sonuclar/ klasöründeki bir tabloyu sözlük listesi olarak okur."""
    return pd.read_csv(SONUC_KLASORU / dosya_adi, encoding="utf-8").to_dict(orient="records")


@asynccontextmanager
async def baslangic(app):
    """Modeli ve sonuçları sunucu açılırken bir kez yükler; her istekte diskten okumak yavaş olurdu."""
    app.state.model = joblib.load(MODEL_YOLU)
    app.state.bilgi = json.loads(MODEL_BILGISI_YOLU.read_text(encoding="utf-8"))
    app.state.sonuclar = {
        "karsilastirma": tabloyu_oku("test_karsilastirma.csv"),
        "optimizasyon": tabloyu_oku("optimizasyon.csv"),
        "final_test": tabloyu_oku("final_model_test.csv"),
    }
    yield


app = FastAPI(title="Kalp Hastalığı Risk Tahmini", lifespan=baslangic)
app.mount("/static", StaticFiles(directory=STATIK_KLASORU), name="static")
app.mount("/grafikler", StaticFiles(directory=GRAFIK_KLASORU), name="grafikler")


def hata_mesaji(alan):
    """Geçersiz bir alan için kullanıcıya gösterilecek Türkçe mesajı hazırlar."""
    if alan not in OZELLIK_ADLARI:
        return "Gönderilen bilgiler okunamadı."
    ad = OZELLIK_ADLARI[alan]
    if alan not in GIRDI_ARALIKLARI:
        return f"{ad} için listedeki seçeneklerden birini seçin."
    en_az, en_cok = GIRDI_ARALIKLARI[alan]
    tur = "bir sayı" if alan == "Oldpeak" else "bir tam sayı"
    ek = " Bilmiyorsanız boş bırakın." if alan == "Cholesterol" else ""
    return f"{ad} {en_az} ile {en_cok} arasında {tur} olmalı.{ek}"


@app.exception_handler(RequestValidationError)
async def gecersiz_girdi(istek, hata):
    """Doğrulama hatalarını alan adı ve Türkçe mesajla 422 olarak döndürür."""
    alanlar = dict.fromkeys(str(ayrinti["loc"][-1]) for ayrinti in hata.errors())
    hatalar = [{"alan": alan, "mesaj": hata_mesaji(alan)} for alan in alanlar]
    return JSONResponse(status_code=422, content={"hatalar": hatalar})


@app.get("/", include_in_schema=False)
def tahmin_sayfasi():
    """Tahmin formunu gösterir."""
    return FileResponse(STATIK_KLASORU / "index.html")


@app.get("/karsilastirma", include_in_schema=False)
def karsilastirma_sayfasi():
    """Model karşılaştırma sayfasını gösterir."""
    return FileResponse(STATIK_KLASORU / "karsilastirma.html")


@app.get("/hakkinda", include_in_schema=False)
def hakkinda_sayfasi():
    """Veri, yöntem ve sınırlılıklar sayfasını gösterir."""
    return FileResponse(STATIK_KLASORU / "hakkinda.html")


@app.get("/api/saglik")
def saglik():
    """Uygulamanın ayakta ve modelin yüklü olduğunu bildirir."""
    return {"durum": "calisiyor", "model_yuklu": hasattr(app.state, "model")}


@app.get("/api/model-bilgisi")
def model_bilgisi():
    """Final modeli, eşiği, parametreleri ve karşılaştırma tablolarını döndürür."""
    bilgi = app.state.bilgi
    return {
        "model": bilgi["model"],
        "esik": bilgi["esik"],
        "parametreler": bilgi["parametreler"],
        **app.state.sonuclar,
    }


def uyarilari_hazirla(kisi, egitim_araliklari):
    """Boş bırakılan veya eğitim verisinde hiç görülmemiş değerler için uyarı metinleri üretir."""
    uyarilar = []
    for sutun, (en_az, en_cok) in egitim_araliklari.items():
        ad, deger = OZELLIK_ADLARI[sutun], kisi[sutun]
        if pd.isna(deger):
            uyarilar.append(f"{ad} girilmedi; yerine eğitim verisindeki ortanca değer kullanıldı.")
        elif not en_az <= deger <= en_cok:
            uyarilar.append(
                f"{ad} değeri ({deger_metni(sutun, deger)}), modelin eğitildiği aralığın "
                f"({deger_metni(sutun, en_az)} ile {deger_metni(sutun, en_cok)}) dışında; tahmin daha az güvenilirdir."
            )
    return uyarilar


@app.post("/api/tahmin", response_model=TahminYaniti)
def tahmin(istek: TahminIstegi):
    """Kişinin kalp hastalığı olasılığını hesaplar ve eşikle karşılaştırır."""
    model, bilgi = app.state.model, app.state.bilgi
    kisi = istek.model_dump()
    # Boş kolesterol NaN olur; doldurmayı modelin içindeki ön işleme hattı yapar.
    if kisi["Cholesterol"] is None:
        kisi["Cholesterol"] = np.nan

    olasilik = float(model.predict_proba(pd.DataFrame([kisi])[OZELLIKLER])[0, 1])
    return {
        "olasilik": round(olasilik, 4),
        "esik": bilgi["esik"],
        "sonuc": "Yüksek risk" if olasilik >= bilgi["esik"] else "Düşük risk",
        "etkenler": etkenleri_hesapla(model, kisi, bilgi["tipik_degerler"]),
        "uyarilar": uyarilari_hazirla(kisi, bilgi["egitim_araliklari"]),
    }
