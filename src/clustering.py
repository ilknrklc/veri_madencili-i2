"""Kümeleme (Adım 14-15).

14. Hiyerarşik kümeleme: 7 ülke profili, Cosine mesafesi (1 - Cosine),
    average linkage; dendrogram.
15. K-Means: 714 tarifin malzeme + pişirme yöntemi vektörleri.
    Vektörler birim uzunluğa normalize edilir (Öklid mesafesi Cosine ile
    uyumlu olsun diye). Küme sayısı dirsek (elbow) yöntemiyle seçilir;
    küme x ülke çapraz tablosu çıkarılır.

Girdi:
    results/tables/cuisine_ingredient_profile.csv, cuisine_method_profile.csv  (Adım 10)
    data/processed/european_recipes.csv, feature_matrix.npz                    (Adım 9)

Çıktılar:
    results/figures/dendrogram.png
    results/figures/kmeans_elbow.png
    results/tables/hierarchical_merges.csv
    results/tables/kmeans_elbow.csv
    results/tables/cluster_assignments.csv
    results/tables/kmeans_crosstab.csv
    results/tables/kmeans_top_features.csv

Çalıştırma (proje klasöründe):
    python src/clustering.py
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import sparse

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from cuisine_profiles import load_combined_profile


PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
TABLES_DIR = PROJECT_DIR / "results" / "tables"
FIGURES_DIR = PROJECT_DIR / "results" / "figures"
CSV_OPTIONS = {"sep": ";", "encoding": "utf-8-sig"}
METHOD_PREFIX = "yontem_"

RANDOM_STATE = 42
K_RANGE = range(2, 13)          # dirsek yöntemi için denenecek küme sayıları
COLOR_MAIN = "#c0392b"          # turuncu-kırmızı tema
COLOR_ACCENT = "#e67e22"


# ==================================================
# 14. HİYERARŞİK KÜMELEME
# ==================================================

def hierarchical(profile):
    """Cosine mesafesi ve average linkage ile ülkeleri adım adım birleştirir."""
    distance = 1 - cosine_similarity(profile.values)
    np.fill_diagonal(distance, 0)
    return linkage(squareform(distance, checks=False), method="average")


def merge_table(Z, labels):
    """Linkage çıktısını okunabilir birleşme tablosuna çevirir."""
    clusters = {i: [label] for i, label in enumerate(labels)}
    rows = []
    for step, (a, b, dist, size) in enumerate(Z, start=1):
        merged = clusters[int(a)] + clusters[int(b)]
        clusters[len(labels) + step - 1] = merged
        rows.append({"adim": step, "grup_1": ", ".join(clusters[int(a)]),
                     "grup_2": ", ".join(clusters[int(b)]),
                     "mesafe": round(dist, 4), "benzerlik": round(1 - dist, 4)})
    return pd.DataFrame(rows)


def draw_dendrogram(Z, labels, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    dendrogram(Z, labels=list(labels), ax=ax, color_threshold=0,
               above_threshold_color=COLOR_MAIN, leaf_font_size=12)
    ax.set_title("Mutfakların Hiyerarşik Kümelemesi\n(Cosine mesafesi, average linkage)", fontsize=13)
    ax.set_ylabel("Mesafe (1 − Cosine)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ==================================================
# 15. K-MEANS
# ==================================================

def elbow(Xn):
    """Her k için K-Means'in toplam küme içi hata kareleri (inertia)."""
    inertias = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xn)
        inertias.append(km.inertia_)
    return pd.DataFrame({"k": list(K_RANGE), "inertia": inertias})


def choose_k(elbow_df):
    """Dirsek noktası: inertia eğrisinin en çok büküldüğü k (ikinci fark en büyük)."""
    inertia = elbow_df["inertia"].values
    second_diff = inertia[:-2] - 2 * inertia[1:-1] + inertia[2:]
    return int(elbow_df["k"].values[1:-1][np.argmax(second_diff)])


def draw_elbow(elbow_df, k, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(elbow_df["k"], elbow_df["inertia"], marker="o", color=COLOR_MAIN, linewidth=2)
    chosen = elbow_df[elbow_df["k"] == k]
    ax.scatter(chosen["k"], chosen["inertia"], s=160, color=COLOR_ACCENT, zorder=3,
               label=f"Seçilen k = {k}")
    ax.set_title("K-Means Dirsek Yöntemi", fontsize=13)
    ax.set_xlabel("Küme sayısı (k)")
    ax.set_ylabel("Küme içi hata kareleri toplamı")
    ax.set_xticks(elbow_df["k"])
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def top_features(Xn_dense, labels, names, n=8):
    """Her kümenin merkezinde en ağır basan özellikler (kümeyi tanımlar)."""
    rows = []
    X_bin = (Xn_dense > 0).astype(float)
    for c in sorted(np.unique(labels)):
        share = X_bin[labels == c].mean(axis=0)
        top = np.argsort(share)[::-1][:n]
        rows.append({"kume": c, "tarif_sayisi": int((labels == c).sum()),
                     "en_sik_ozellikler": ", ".join(f"{names[i]} {share[i]:.2f}" for i in top)})
    return pd.DataFrame(rows)


# ==================================================
# ANA AKIŞ
# ==================================================

def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- 14 ----------
    print("========== 14. HİYERARŞİK KÜMELEME ==========")
    profile = load_combined_profile()
    Z = hierarchical(profile)
    merges = merge_table(Z, profile.index)
    merges.to_csv(TABLES_DIR / "hierarchical_merges.csv", index=False, **CSV_OPTIONS)
    print(merges.to_string(index=False))
    for k in (2, 3):
        groups = pd.Series(fcluster(Z, k, criterion="maxclust"), index=profile.index)
        print(f"\n{k} grup:", {g: list(groups[groups == g].index) for g in sorted(groups.unique())})
    draw_dendrogram(Z, profile.index, FIGURES_DIR / "dendrogram.png")
    print("Kaydedildi: results/figures/dendrogram.png")

    # ---------- 15 ----------
    print("\n========== 15. K-MEANS ==========")
    recipes = pd.read_csv(PROCESSED_DIR / "european_recipes.csv",
                          usecols=["Name", "Selected_Cuisine"], **CSV_OPTIONS)
    X = sparse.load_npz(PROCESSED_DIR / "feature_matrix.npz").astype(float)
    names = pd.read_csv(PROCESSED_DIR / "feature_names.csv", encoding="utf-8-sig")["feature"].values
    Xn = normalize(X)                         # birim uzunluk: Öklid ~ Cosine

    elbow_df = elbow(Xn)
    k = choose_k(elbow_df)
    elbow_df.to_csv(TABLES_DIR / "kmeans_elbow.csv", index=False, **CSV_OPTIONS)
    draw_elbow(elbow_df, k, FIGURES_DIR / "kmeans_elbow.png")
    print(elbow_df.round(2).to_string(index=False))
    print("Seçilen küme sayısı (dirsek):", k)

    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xn)
    labels = km.labels_
    recipes["kume"] = labels
    recipes.to_csv(TABLES_DIR / "cluster_assignments.csv", index=False, **CSV_OPTIONS)

    crosstab = pd.crosstab(recipes["kume"], recipes["Selected_Cuisine"], margins=True,
                           margins_name="Toplam")
    crosstab.to_csv(TABLES_DIR / "kmeans_crosstab.csv", **CSV_OPTIONS)
    print("\nKüme x ülke çapraz tablosu:\n", crosstab.to_string())

    feats = top_features(Xn.toarray(), labels, names)
    feats.to_csv(TABLES_DIR / "kmeans_top_features.csv", index=False, **CSV_OPTIONS)
    print("\nKümeleri tanımlayan özellikler:")
    for row in feats.itertuples():
        print(f"  Küme {row.kume} ({row.tarif_sayisi} tarif): {row.en_sik_ozellikler}")
    print("\nKaydedildi: dendrogram, dirsek grafiği, çapraz tablo ve küme atamaları")


if __name__ == "__main__":
    main()
