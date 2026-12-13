"""Benzerlik analizi (Adım 11-13).

11. Ülke profillerinden 7 x 7 Cosine ve Jaccard benzerlik matrisleri
    (malzeme + pişirme yöntemi birlikte); bir değer elle doğrulanır.
12. Benzerlik matrislerinin ısı haritaları (turuncu-kırmızı palet).
13. Tarif düzeyinde en benzer tarif çiftleri (aynı ve farklı mutfaklardan).

Girdi:
    results/tables/cuisine_ingredient_profile.csv, cuisine_method_profile.csv  (Adım 10)
    data/processed/european_recipes.csv, feature_matrix.npz                    (Adım 9)

Çıktılar:
    results/tables/similarity_matrix_cosine.csv
    results/tables/similarity_matrix_jaccard.csv
    results/tables/similar_recipes.csv
    results/figures/heatmap_cosine.png
    results/figures/heatmap_jaccard.png

Çalıştırma (proje klasöründe):
    python src/similarity.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import sparse

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import cosine_similarity

from cuisine_profiles import load_combined_profile


PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
TABLES_DIR = PROJECT_DIR / "results" / "tables"
FIGURES_DIR = PROJECT_DIR / "results" / "figures"
CSV_OPTIONS = {"sep": ";", "encoding": "utf-8-sig"}

CHARACTERISTIC_SHARE = 0.05   # Jaccard: mutfağın tariflerinin en az %5'inde geçen özellik
TOP_N_PAIRS = 30              # her listede gösterilecek tarif çifti sayısı
HEATMAP_CMAP = "OrRd"         # turuncu-kırmızı sıralı palet


# ==================================================
# 11. BENZERLİK MATRİSLERİ
# ==================================================

def cosine_matrix(profile):
    """Kullanım oranı vektörleri arasındaki açıya dayalı benzerlik."""
    return pd.DataFrame(cosine_similarity(profile.values),
                        index=profile.index, columns=profile.index)


def jaccard_matrix(profile):
    """Karakteristik özellik kümelerinin örtüşmesi: ortak / toplam farklı."""
    binary = (profile >= CHARACTERISTIC_SHARE).values
    return pd.DataFrame(1 - pairwise_distances(binary, metric="jaccard"),
                        index=profile.index, columns=profile.index)


def matrix_to_pairs(matrix, value_name):
    """Simetrik matrisi her çift bir kez olacak şekilde sıralı listeye çevirir."""
    mask = np.triu(np.ones(matrix.shape, dtype=bool), k=1)
    pairs = matrix.where(mask).stack().dropna().reset_index()
    pairs.columns = ["mutfak_1", "mutfak_2", value_name]
    return pairs.sort_values(value_name, ascending=False).reset_index(drop=True)


def verify_by_hand(profile, cos, jac, a="Italian", b="Spanish"):
    """Bir mutfak çifti için Cosine ve Jaccard'ı formülle elle hesaplar."""
    x, y = profile.loc[a].values, profile.loc[b].values
    cos_hand = (x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))
    set_a = set(profile.columns[profile.loc[a] >= CHARACTERISTIC_SHARE])
    set_b = set(profile.columns[profile.loc[b] >= CHARACTERISTIC_SHARE])
    jac_hand = len(set_a & set_b) / len(set_a | set_b)
    print(f"\nElle doğrulama ({a} - {b}):")
    print(f"  Cosine : elle {cos_hand:.4f} | kütüphane {cos.loc[a, b]:.4f}")
    print(f"  Jaccard: {len(set_a & set_b)} ortak / {len(set_a | set_b)} toplam = "
          f"{jac_hand:.4f} | kütüphane {jac.loc[a, b]:.4f}")
    assert np.isclose(cos_hand, cos.loc[a, b]) and np.isclose(jac_hand, jac.loc[a, b])


# ==================================================
# 12. ISI HARİTALARI
# ==================================================

def draw_heatmap(matrix, title, path):
    """7 x 7 benzerlik ısı haritası; değerler hücrelerde yazılı."""
    off_diag = matrix.values[~np.eye(len(matrix), dtype=bool)]
    vmin = np.floor(off_diag.min() * 20) / 20          # 0.05'lik adıma aşağı yuvarla

    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(matrix, cmap=HEATMAP_CMAP, vmin=vmin, vmax=1, annot=True, fmt=".2f",
                square=True, linewidths=1, linecolor="white",
                cbar_kws={"label": "Benzerlik"}, ax=ax)
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ==================================================
# 13. BENZER TARİF ÇİFTLERİ
# ==================================================

def similar_recipe_pairs(recipes, X):
    """Bütün tarif çiftlerinin Cosine benzerliği; aynı adlı çiftler çıkarılır."""
    sim = cosine_similarity(X)
    i, j = np.triu_indices(len(recipes), k=1)
    pairs = pd.DataFrame({"a": i, "b": j, "cosine": sim[i, j]})
    pairs = pairs[pairs["cosine"] > 0]

    names = recipes["Name"].str.strip().values
    cuisines = recipes["Selected_Cuisine"].values
    pairs["tarif_1"], pairs["tarif_2"] = names[pairs["a"]], names[pairs["b"]]
    pairs["mutfak_1"], pairs["mutfak_2"] = cuisines[pairs["a"]], cuisines[pairs["b"]]
    pairs = pairs[pairs["tarif_1"].str.lower() != pairs["tarif_2"].str.lower()]
    pairs["ayni_mutfak"] = pairs["mutfak_1"] == pairs["mutfak_2"]
    return pairs.sort_values("cosine", ascending=False).reset_index(drop=True)


def diverse_top(pairs, n):
    """Her tarifin en fazla bir kez geçtiği en benzer n çift."""
    used, selected = set(), []
    for row in pairs.itertuples():
        if row.a in used or row.b in used:
            continue
        selected.append(row.Index)
        used.update([row.a, row.b])
        if len(selected) == n:
            break
    return pairs.loc[selected]


def common_features(recipes, a, b):
    """İki tarifin ortak malzemeleri ve pişirme yöntemleri."""
    ing = set(recipes.at[a, "Ingredient_List"]) & set(recipes.at[b, "Ingredient_List"])
    met = set(recipes.at[a, "Cooking_Method_List"]) & set(recipes.at[b, "Cooking_Method_List"])
    return ", ".join(sorted(ing)), ", ".join(sorted(met))


# ==================================================
# ANA AKIŞ
# ==================================================

def run_similarity(suffix=""):
    """Adım 11: profillerden Cosine ve Jaccard matrislerini hesaplar."""
    profile = load_combined_profile(suffix)
    return profile, cosine_matrix(profile), jaccard_matrix(profile)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- 11 ----------
    print("========== 11. BENZERLİK MATRİSLERİ ==========")
    profile, cos, jac = run_similarity()
    print("Profil (mutfak x özellik):", profile.shape)
    cos.to_csv(TABLES_DIR / "similarity_matrix_cosine.csv", **CSV_OPTIONS)
    jac.to_csv(TABLES_DIR / "similarity_matrix_jaccard.csv", **CSV_OPTIONS)
    print("\nCosine:\n", cos.round(3).to_string())
    print("\nJaccard:\n", jac.round(3).to_string())
    verify_by_hand(profile, cos, jac)

    pairs = matrix_to_pairs(cos, "cosine").merge(matrix_to_pairs(jac, "jaccard"),
                                                 on=["mutfak_1", "mutfak_2"])
    print("\nMutfak çiftleri (Cosine'e göre):\n", pairs.round(3).to_string(index=False))

    # ---------- 12 ----------
    print("\n========== 12. ISI HARİTALARI ==========")
    draw_heatmap(cos, "Mutfaklar Arası Cosine Benzerliği\n(malzeme + pişirme yöntemi)",
                 FIGURES_DIR / "heatmap_cosine.png")
    draw_heatmap(jac, "Mutfaklar Arası Jaccard Benzerliği\n(karakteristik malzeme + pişirme yöntemi)",
                 FIGURES_DIR / "heatmap_jaccard.png")
    print("Kaydedildi: results/figures/heatmap_cosine.png, heatmap_jaccard.png")

    # ---------- 13 ----------
    print("\n========== 13. BENZER TARİF ÇİFTLERİ ==========")
    recipes = pd.read_csv(PROCESSED_DIR / "european_recipes.csv", **CSV_OPTIONS)
    for column in ["Ingredient_List", "Cooking_Method_List"]:
        recipes[column] = recipes[column].apply(json.loads)
    X = sparse.load_npz(PROCESSED_DIR / "feature_matrix.npz")

    recipe_pairs = similar_recipe_pairs(recipes, X)
    print("Karşılaştırılan tarif çifti:", len(recipe_pairs))
    lists = [
        diverse_top(recipe_pairs[recipe_pairs["ayni_mutfak"]], TOP_N_PAIRS).assign(liste="ayni_mutfak"),
        diverse_top(recipe_pairs[~recipe_pairs["ayni_mutfak"]], TOP_N_PAIRS).assign(liste="farkli_mutfak"),
    ]
    out = pd.concat(lists, ignore_index=True)
    common = [common_features(recipes, a, b) for a, b in zip(out["a"], out["b"])]
    out["ortak_malzemeler"] = [c[0] for c in common]
    out["ortak_yontemler"] = [c[1] for c in common]
    out = out[["liste", "tarif_1", "mutfak_1", "tarif_2", "mutfak_2", "cosine",
               "ortak_malzemeler", "ortak_yontemler"]]
    out.to_csv(TABLES_DIR / "similar_recipes.csv", index=False, **CSV_OPTIONS)

    show = ["tarif_1", "mutfak_1", "tarif_2", "mutfak_2", "cosine"]
    for name in ["ayni_mutfak", "farkli_mutfak"]:
        print(f"\nEn benzer 8 çift ({name}):")
        print(out[out["liste"] == name][show].head(8).round(3).to_string(index=False))
    print("\nKaydedildi: results/tables/similar_recipes.csv")


if __name__ == "__main__":
    main()
