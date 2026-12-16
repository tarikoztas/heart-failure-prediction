"""Karşılaştırılan dört model ve GridSearchCV'de denenecek ayarları."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.ayarlar import RASTGELE_TOHUM
from src.on_isleme import on_isleme_kur


def modelleri_kur():
    """Varsayılan ayarlı dört modeli döndürür."""
    return {
        "Lojistik Regresyon": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(),
        "Karar Ağacı": DecisionTreeClassifier(random_state=RASTGELE_TOHUM),
        "Random Forest": RandomForestClassifier(random_state=RASTGELE_TOHUM),
    }


# "model__" öneki, ayarın Pipeline içindeki "model" adımına ait olduğunu söyler.
ARAMA_UZAYLARI = {
    "Lojistik Regresyon": {
        "model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
        "model__class_weight": [None, "balanced"],
    },
    "KNN": {
        "model__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31, 41],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
    },
    "Karar Ağacı": {
        "model__max_depth": [2, 3, 4, 5, 6, 8, None],
        "model__min_samples_leaf": [1, 5, 10, 20],
        "model__criterion": ["gini", "entropy"],
    },
    "Random Forest": {
        "model__n_estimators": [200, 400],
        "model__max_depth": [4, 6, 8, None],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.5],
    },
}


def hat_kur(model, **on_isleme_ayarlari):
    """Ön işleme ile modeli tek bir Pipeline içinde birleştirir."""
    # Tek hat sayesinde çapraz doğrulamanın her katında ön işleme de yalnızca o katın eğitim kısmından öğrenir.
    return Pipeline([("on_isleme", on_isleme_kur(**on_isleme_ayarlari)), ("model", model)])
