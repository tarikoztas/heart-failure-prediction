"""Tahmin isteğinin ve yanıtının yapısı; girdi kuralları burada tanımlanır."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.ayarlar import GIRDI_ARALIKLARI


def aralik(sutun, **ek_ayarlar):
    """Sayısal alan için izin verilen en küçük ve en büyük değeri tanımlar."""
    en_az, en_cok = GIRDI_ARALIKLARI[sutun]
    return Field(ge=en_az, le=en_cok, **ek_ayarlar)


class TahminIstegi(BaseModel):
    """Bir kişinin 11 klinik bilgisi. Alan adları veri setindeki sütun adlarıyla aynıdır."""

    # Yanlış yazılan alan adı sessizce yok sayılmasın, hata versin.
    model_config = ConfigDict(extra="forbid")

    Age: int = aralik("Age")
    Sex: Literal["M", "F"]
    ChestPainType: Literal["TA", "ATA", "NAP", "ASY"]
    RestingBP: int = aralik("RestingBP")
    Cholesterol: int | None = aralik("Cholesterol", default=None)
    FastingBS: Literal[0, 1]
    RestingECG: Literal["Normal", "ST", "LVH"]
    MaxHR: int = aralik("MaxHR")
    ExerciseAngina: Literal["Y", "N"]
    Oldpeak: float = aralik("Oldpeak", allow_inf_nan=False)
    ST_Slope: Literal["Up", "Flat", "Down"]


class Etken(BaseModel):
    """Tahminde öne çıkan bir değer ve olasılığa etkisi."""

    ozellik: str
    deger: str
    etki: float


class TahminYaniti(BaseModel):
    """Tahmin sonucu."""

    olasilik: float
    esik: float
    sonuc: Literal["Yüksek risk", "Düşük risk"]
    etkenler: list[Etken]
    uyarilar: list[str]
