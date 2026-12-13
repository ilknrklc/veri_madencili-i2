"""Ülke (mutfak) profilleri: malzemelerin ve pişirme yöntemlerinin kullanım oranı.

Tarif x özellik 0/1 matrisinin mutfağa göre ortalaması alınır. 0 ve 1'lerin
ortalaması bir oran verir: örneğin Greek satırında "olive oil" = 0.46 ise
Yunan tariflerinin %46'sında zeytinyağı vardır. Her mutfakta aynı sayıda
tarif olduğu için profiller doğrudan karşılaştırılabilir.

Sonuç iki ayrı tablo olarak kaydedilir:
    - Malzeme kullanım oranları         (mutfak x malzeme)
    - Pişirme yöntemi kullanım oranları (mutfak x yöntem)
Benzerlik hesabında (Adım 11) iki tablo yan yana birleştirilerek
malzeme ve pişirme yöntemi birlikte kullanılır (load_combined_profile).

Girdi:
    data/processed/european_recipes*.csv   (Selected_Cuisine sütunu)
    data/processed/feature_matrix*.npz     (src/vectorize.py ile üretilir)
    data/processed/feature_names*.csv

Çıktılar:
    results/tables/cuisine_ingredient_profile*.csv
    results/tables/cuisine_method_profile*.csv

Çalıştırma (proje klasöründe):
    python src/cuisine_profiles.py
"""

from pathlib import Path

import pandas as pd
from scipy import sparse


PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
TABLES_DIR = PROJECT_DIR / "results" / "tables"
CSV_OPTIONS = {"sep": ";", "encoding": "utf-8-sig"}
METHOD_PREFIX = "yontem_"

SUFFIXES = ["", "_seed1", "_seed7"]   # ana veri ve kararlılık örneklemleri


def load(suffix):
    """Tarif tablosunu, özellik matrisini ve özellik adlarını okur."""
    recipes = pd.read_csv(PROCESSED_DIR / f"european_recipes{suffix}.csv",
                          usecols=["Name", "Selected_Cuisine"], **CSV_OPTIONS)
    X = sparse.load_npz(PROCESSED_DIR / f"feature_matrix{suffix}.npz")
    names = pd.read_csv(PROCESSED_DIR / f"feature_names{suffix}.csv",
                        encoding="utf-8-sig")["feature"].values
    if X.shape != (len(recipes), len(names)):
        raise ValueError(f"Boyutlar uyuşmuyor: matris {X.shape}, tarif {len(recipes)}, özellik {len(names)}")
    return recipes, X, names


def build_profiles(recipes, X, names):
    """Malzeme ve pişirme yöntemi kullanım oranı tablolarını (0-1) ayrı ayrı döndürür."""
    matrix = pd.DataFrame(X.toarray(), columns=names)
    profile = matrix.groupby(recipes["Selected_Cuisine"].values).mean()

    is_method = profile.columns.str.startswith(METHOD_PREFIX)
    ingredient_profile = profile.loc[:, ~is_method]
    method_profile = profile.loc[:, is_method]
    method_profile.columns = method_profile.columns.str[len(METHOD_PREFIX):]
    method_profile = method_profile[method_profile.mean().sort_values(ascending=False).index]
    return ingredient_profile, method_profile


def load_combined_profile(suffix=""):
    """Adım 11 için: iki tabloyu okuyup malzeme + pişirme yöntemi olarak birleştirir."""
    ingredients = pd.read_csv(TABLES_DIR / f"cuisine_ingredient_profile{suffix}.csv",
                              index_col=0, **CSV_OPTIONS)
    methods = pd.read_csv(TABLES_DIR / f"cuisine_method_profile{suffix}.csv",
                          index_col=0, **CSV_OPTIONS)
    return pd.concat([ingredients, methods.add_prefix(METHOD_PREFIX)], axis=1)


def print_summary(ingredient_profile, method_profile):
    """Her mutfak için en sık 8 malzeme ve pişirme yöntemi tablosu."""
    print("\nEn sık 8 malzeme:")
    for cuisine, row in ingredient_profile.iterrows():
        top = row.sort_values(ascending=False).head(8)
        print(f"  {cuisine:8s}", ", ".join(f"{k} {v:.2f}" for k, v in top.items()))
    print("\nPişirme yöntemi kullanım oranları:")
    print(method_profile.round(2).to_string())


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    for suffix in SUFFIXES:
        if not (PROCESSED_DIR / f"feature_matrix{suffix}.npz").exists():
            print(f"feature_matrix{suffix}.npz bulunamadı, atlandı.")
            continue

        recipes, X, names = load(suffix)
        ingredient_profile, method_profile = build_profiles(recipes, X, names)

        ingredient_path = TABLES_DIR / f"cuisine_ingredient_profile{suffix}.csv"
        method_path = TABLES_DIR / f"cuisine_method_profile{suffix}.csv"
        ingredient_profile.to_csv(ingredient_path, **CSV_OPTIONS)
        method_profile.to_csv(method_path, **CSV_OPTIONS)

        print(f"\n========== Profil{suffix or ' (ana veri)'} ==========")
        print("Malzeme tablosu (mutfak x malzeme):", ingredient_profile.shape)
        print("Pişirme yöntemi tablosu (mutfak x yöntem):", method_profile.shape)
        if suffix == "":
            print_summary(ingredient_profile, method_profile)
        print("Kaydedildi:", ingredient_path.name, "ve", method_path.name)


if __name__ == "__main__":
    main()
