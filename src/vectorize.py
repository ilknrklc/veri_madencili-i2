"""Vektörleştirme: her tarifi malzeme + pişirme yöntemi 0/1 vektörüne çevirir.

Her satır bir tarif, her sütun bir malzeme ya da pişirme yöntemi.
Tarifte varsa 1, yoksa 0. Pişirme yöntemlerinin başına "yontem_" eklenir
ki bir malzeme adıyla karışmasın (ör. "yontem_bake").

Girdi:
    data/processed/european_recipes.csv          (src/preprocess.py ile üretilir)
    data/processed/european_recipes_seed1.csv    (varsa)
    data/processed/european_recipes_seed7.csv    (varsa)

Çıktılar (her girdi dosyası için):
    data/processed/feature_matrix*.npz           tarif x özellik seyrek matris
    data/processed/feature_names*.csv            sütun adları (matrisle aynı sırada)

Matrisin satır sırası, girdi CSV dosyasının satır sırasıyla aynıdır.
Her satırın mutfağı CSV'deki Selected_Cuisine sütunundan alınır.

Çalıştırma (proje klasöründe):
    python src/vectorize.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import MultiLabelBinarizer


PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
CSV_OPTIONS = {"sep": ";", "encoding": "utf-8-sig"}
METHOD_PREFIX = "yontem_"

# (girdi dosyası, çıktı son eki)
INPUTS = [
    ("european_recipes.csv", ""),
    ("european_recipes_seed1.csv", "_seed1"),
    ("european_recipes_seed7.csv", "_seed7"),
]


def load_recipes(path):
    """Veriyi okur, liste sütunlarını Python listesine çevirir."""
    df = pd.read_csv(path, **CSV_OPTIONS)
    df["Ingredient_List"] = df["Ingredient_List"].apply(json.loads)
    df["Cooking_Method_List"] = df["Cooking_Method_List"].apply(json.loads)
    return df


def build_features(df):
    """Her tarif için tek liste: malzemeler + "yontem_" önekli pişirme yöntemleri."""
    return [
        ingredients + [METHOD_PREFIX + m for m in methods]
        for ingredients, methods in zip(df["Ingredient_List"], df["Cooking_Method_List"])
    ]


def vectorize(features):
    """Özellik listelerini tarif x özellik 0/1 seyrek matrise çevirir."""
    mlb = MultiLabelBinarizer(sparse_output=True)
    X = mlb.fit_transform(features).tocsr().astype(np.uint8)
    names = mlb.classes_

    # Sütunları en sık kullanılandan en aza sırala (eşitlikte alfabetik)
    counts = np.asarray(X.sum(axis=0)).ravel()
    order = sorted(range(len(names)), key=lambda i: (-counts[i], names[i]))
    return X[:, order], names[order]


def report(df, X, names):
    """Matrisin boyutunu ve temel kontrolleri yazdırır."""
    is_method = np.array([n.startswith(METHOD_PREFIX) for n in names])
    row_sums = np.asarray(X.sum(axis=1)).ravel()
    ingredient_sums = np.asarray(X[:, ~is_method].sum(axis=1)).ravel()
    method_sums = np.asarray(X[:, is_method].sum(axis=1)).ravel()

    print("Matris boyutu (tarif x özellik):", X.shape)
    print("Malzeme sütunu:", int((~is_method).sum()))
    print("Pişirme yöntemi sütunu:", int(is_method.sum()),
          "->", [n[len(METHOD_PREFIX):] for n in names[is_method]])
    print("Tarif başına ortalama: malzeme", round(ingredient_sums.mean(), 2),
          "| pişirme yöntemi", round(method_sums.mean(), 2))
    print("Hiç özelliği olmayan tarif:", int((row_sums == 0).sum()))
    print("Pişirme yöntemi olmayan tarif:", int((method_sums == 0).sum()))
    print("Doluluk oranı (1 olan hücre):", f"{X.nnz / (X.shape[0] * X.shape[1]):.4f}")

    # Kontrol: matristeki 1 sayısı, listelerdeki öğe sayısıyla aynı olmalı
    expected = df["Ingredient_List"].str.len() + df["Cooking_Method_List"].str.len()
    assert (row_sums == expected.values).all(), "Satır toplamları listelerle uyuşmuyor!"
    print("Kontrol: satır toplamları listelerle uyuşuyor.")


def main():
    for file_name, suffix in INPUTS:
        path = PROCESSED_DIR / file_name
        if not path.exists():
            print(f"\n{file_name} bulunamadı, atlandı.")
            continue

        print(f"\n========== {file_name} ==========")
        df = load_recipes(path)
        X, names = vectorize(build_features(df))
        report(df, X, names)

        matrix_path = PROCESSED_DIR / f"feature_matrix{suffix}.npz"
        names_path = PROCESSED_DIR / f"feature_names{suffix}.csv"
        sparse.save_npz(matrix_path, X)
        pd.Series(names, name="feature").to_csv(names_path, index=False, encoding="utf-8-sig")
        print("Kaydedildi:", matrix_path.relative_to(PROJECT_DIR), "ve", names_path.name)

        if suffix == "":
            save_readable(df, X, names)


def save_readable(df, X, names):
    """Tarif x özellik 0/1 matrisini Excel'de açılabilen CSV olarak kaydeder."""
    tables_dir = PROJECT_DIR / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Her satır bir tarif, her sütun bir malzeme ya da pişirme yöntemi (0/1)
    matrix = pd.DataFrame(X.toarray(), columns=names)
    matrix.insert(0, "Selected_Cuisine", df["Selected_Cuisine"].values)
    matrix.insert(0, "Name", df["Name"].values)
    matrix.to_csv(tables_dir / "feature_matrix.csv", index=False, **CSV_OPTIONS)

    print("Matris tablosu: results/tables/feature_matrix.csv")


if __name__ == "__main__":
    main()
