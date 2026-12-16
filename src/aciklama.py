"""Tek bir tahminde hangi değerlerin öne çıktığını basit bir karşılaştırmayla hesaplar."""

import pandas as pd

from src.ayarlar import DEGER_ADLARI, OZELLIK_ADLARI, OZELLIKLER, SAYISAL_SUTUNLAR


def tipik_saglikli_degerler(X_egitim, y_egitim):
    """Eğitim setindeki sağlıklı grubun tipik değerlerini bulur: sayısalda medyan, kategorikte en sık görülen."""
    saglikli = X_egitim[y_egitim == 0]
    return {
        sutun: float(saglikli[sutun].median()) if sutun in SAYISAL_SUTUNLAR else saglikli[sutun].mode()[0]
        for sutun in OZELLIKLER
    }


def deger_metni(sutun, deger):
    """Ham değeri ekranda gösterilecek Türkçe metne çevirir."""
    if sutun in DEGER_ADLARI:
        return DEGER_ADLARI[sutun][deger]
    return f"{deger:g}".replace(".", ",")


def etkenleri_hesapla(model, kisi, tipik_degerler, adet=5):
    """Kişinin her değerini tipik sağlıklı değerle değiştirip olasılıktaki farkı ölçer, en büyükleri döndürür.

    Pozitif etki, kişinin kendi değerinin olasılığı artırdığını gösterir.
    """
    # Kullanıcının bilmediği (boş) değer bir "etken" olarak gösterilmez.
    sutunlar = [sutun for sutun in OZELLIKLER if pd.notna(kisi[sutun])]
    # İlk satır kişinin kendisi; sonraki her satırda yalnızca bir değer değiştirilmiştir.
    satirlar = [kisi] + [{**kisi, sutun: tipik_degerler[sutun]} for sutun in sutunlar]
    olasiliklar = model.predict_proba(pd.DataFrame(satirlar)[OZELLIKLER])[:, 1]

    etkenler = [
        {
            "ozellik": OZELLIK_ADLARI[sutun],
            "deger": deger_metni(sutun, kisi[sutun]),
            "etki": round(float(olasiliklar[0] - yeni_olasilik), 4),
        }
        for sutun, yeni_olasilik in zip(sutunlar, olasiliklar[1:])
    ]
    etkenler = [etken for etken in etkenler if etken["etki"] != 0]
    return sorted(etkenler, key=lambda etken: abs(etken["etki"]), reverse=True)[:adet]
