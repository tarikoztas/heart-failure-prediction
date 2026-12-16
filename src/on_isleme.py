"""Ön işleme hattını kurar: ölçekleme, eksik doldurma ve kategorileri sayıya çevirme."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from src.ayarlar import IKILI_SUTUNLAR, KATEGORIK_SUTUNLAR, SAYISAL_SUTUNLAR


def on_isleme_kur(doldurma="Medyan", olcekleme="StandardScaler", kolesterol_eksik=False):
    """Seçilen doldurma ve ölçekleme yöntemiyle, henüz eğitilmemiş ön işleme hattını döndürür."""
    doldurucu = SimpleImputer(strategy="median") if doldurma == "Medyan" else KNNImputer(n_neighbors=5)
    olcekleyici = StandardScaler() if olcekleme == "StandardScaler" else MinMaxScaler()

    # Önce ölçeklenir: KNNImputer kayıtlar arası uzaklığa bakar, ölçeklenmezse
    # kolesterol gibi büyük sayılı sütunlar uzaklığı tek başına belirler.
    sayisal_hat = Pipeline([("olcekle", olcekleyici), ("doldur", doldurucu)])

    adimlar = [
        ("sayisal", sayisal_hat, SAYISAL_SUTUNLAR),
        ("kategorik", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), KATEGORIK_SUTUNLAR),
        ("ikili", "passthrough", IKILI_SUTUNLAR),
    ]
    if kolesterol_eksik:
        # "Kolesterol ölçülmemiş mi?" sorusunu 0/1 sütunu olarak ekler (yalnızca Deney B'de denenir).
        adimlar.append(("kolesterol_eksik", MissingIndicator(features="all"), ["Cholesterol"]))
    return ColumnTransformer(adimlar)
