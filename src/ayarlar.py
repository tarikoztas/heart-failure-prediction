"""Projenin bütün sabitleri: yollar, sütun listeleri, aralıklar ve Türkçe karşılıklar."""

from pathlib import Path

RASTGELE_TOHUM = 42
TEST_ORANI = 0.20
KAT_SAYISI = 5

# Yollar proje köküne göre kurulur; böylece proje hangi bilgisayarda olursa olsun çalışır.
KOK = Path(__file__).resolve().parent.parent
VERI_YOLU = KOK / "data" / "raw" / "heart.csv"
MODEL_YOLU = KOK / "models" / "model.joblib"
MODEL_BILGISI_YOLU = KOK / "models" / "model_bilgisi.json"
SONUC_KLASORU = KOK / "sonuclar"
GRAFIK_KLASORU = SONUC_KLASORU / "grafikler"
STATIK_KLASORU = KOK / "app" / "static"

HEDEF = "HeartDisease"
SAYISAL_SUTUNLAR = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
KATEGORIK_SUTUNLAR = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
IKILI_SUTUNLAR = ["FastingBS"]
OZELLIKLER = SAYISAL_SUTUNLAR + KATEGORIK_SUTUNLAR + IKILI_SUTUNLAR

# Bu sütunlarda 0 değeri canlı bir insan için mümkün değildir; "ölçülmemiş" demektir.
SAHTE_SIFIR_SUTUNLARI = ["Cholesterol", "RestingBP"]

# Uygulamanın kabul ettiği en küçük ve en büyük değerler.
GIRDI_ARALIKLARI = {
    "Age": (18, 100),
    "RestingBP": (60, 250),
    "Cholesterol": (50, 700),
    "MaxHR": (60, 220),
    "Oldpeak": (-3, 7),
}

# Ekranda ve grafiklerde veri setinin İngilizce sütun adları yerine bunlar gösterilir.
OZELLIK_ADLARI = {
    "Age": "Yaş",
    "Sex": "Cinsiyet",
    "ChestPainType": "Göğüs ağrısı tipi",
    "RestingBP": "Dinlenme tansiyonu",
    "Cholesterol": "Kolesterol",
    "FastingBS": "Açlık kan şekeri",
    "RestingECG": "Dinlenme EKG'si",
    "MaxHR": "En yüksek nabız",
    "ExerciseAngina": "Egzersizle gelen göğüs ağrısı",
    "Oldpeak": "ST çökmesi (Oldpeak)",
    "ST_Slope": "ST eğimi",
}

DEGER_ADLARI = {
    "Sex": {"M": "Erkek", "F": "Kadın"},
    "ChestPainType": {
        "TA": "Tipik anjina",
        "ATA": "Atipik anjina",
        "NAP": "Anjina dışı ağrı",
        "ASY": "Belirti yok",
    },
    "RestingECG": {
        "Normal": "Normal",
        "ST": "ST-T anormalliği",
        "LVH": "Sol karıncık kalınlaşması",
    },
    "ExerciseAngina": {"Y": "Var", "N": "Yok"},
    "ST_Slope": {"Up": "Yukarı", "Flat": "Düz", "Down": "Aşağı"},
    "FastingBS": {0: "120 mg/dL veya altı", 1: "120 mg/dL üstü"},
}
