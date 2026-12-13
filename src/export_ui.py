"""Arayüz (index.html) için güncel veri aktarımı.

Çalıştırma (proje kök dizininde):
    python src/export_ui.py

Görevleri:
    1. data/processed/european_recipes.csv ve feature_matrix.npz dosyalarını okur.
    2. Cosine ve Jaccard benzerlik matrislerini hesaplar.
    3. K-Means (k=3) kümeleme ve hiyerarşik kümeleme (average linkage) sırasını üretir.
    4. Her mutfağın en sık, ayırt edici malzemelerini ve ikili karşılaştırmalarını çıkarır.
    5. Sonuçları data/processed/ui_data.json olarak kaydeder ve index.html dosyasını günceller.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
CSV_FILE = PROCESSED_DIR / "european_recipes.csv"
MATRIX_FILE = PROCESSED_DIR / "feature_matrix.npz"
NAMES_FILE = PROCESSED_DIR / "feature_names.csv"
JSON_OUT = PROCESSED_DIR / "ui_data.json"
HTML_FILE = PROJECT_DIR / "index.html"

CUISINE_ORDER = ["Italian", "Spanish", "Greek", "French", "German", "British", "Irish"]
CUISINE_TR = {
    "Italian": "İtalyan",
    "Spanish": "İspanyol",
    "Greek": "Yunan",
    "French": "Fransız",
    "German": "Alman",
    "British": "İngiliz",
    "Irish": "İrlandalı",
}
STOP_INGREDIENTS = {"salt", "water"}
METHOD_PREFIX = "yontem_"


def main():
    if not CSV_FILE.exists():
        raise FileNotFoundError(f"Önce preprocess.py çalıştırılmalı: {CSV_FILE}")

    df = pd.read_csv(CSV_FILE, sep=";", encoding="utf-8-sig")
    df["Ingredient_List"] = df["Ingredient_List"].apply(json.loads)
    df["Cooking_Method_List"] = df["Cooking_Method_List"].apply(json.loads)

    # Mutfak bazlı frekans profilleri
    n_cuisines = len(CUISINE_ORDER)
    all_ingredients = sorted({ing for items in df["Ingredient_List"] for ing in items})
    all_methods = sorted({m for items in df["Cooking_Method_List"] for m in items})

    ing_freq = pd.DataFrame(0.0, index=CUISINE_ORDER, columns=all_ingredients)
    met_freq = pd.DataFrame(0.0, index=CUISINE_ORDER, columns=all_methods)
    examples = {}
    avg_ings = {}

    for c in CUISINE_ORDER:
        sub = df[df["Selected_Cuisine"] == c]
        total = max(len(sub), 1)
        avg_ings[c] = round(float(sub["Ingredient_List"].str.len().mean()), 1)
        examples[c] = sub["Name"].dropna().head(3).tolist()

        ing_counts = pd.Series([i for items in sub["Ingredient_List"] for i in items]).value_counts()
        for k, v in ing_counts.items():
            ing_freq.loc[c, k] = round(float(v / total), 3)

        met_counts = pd.Series([m for items in sub["Cooking_Method_List"] for m in items]).value_counts()
        for k, v in met_counts.items():
            met_freq.loc[c, k] = round(float(v / total), 3)

    # Birleşik profil matrisi (malzeme + pişirme yöntemi)
    combined_profile = pd.concat([ing_freq, met_freq.add_prefix(METHOD_PREFIX)], axis=1)

    # 1. Cosine Benzerliği (malzeme + pişirme yöntemi)
    sim_cosine = np.round(cosine_similarity(combined_profile.values), 3)

    # 2. Jaccard Benzerliği (karakteristik malzeme + pişirme yöntemi eşik > 0.10)
    binary_profile = (combined_profile.values >= 0.10).astype(int)
    jaccard_dist = squareform(pdist(binary_profile, metric="jaccard"))
    sim_jaccard = np.round(1.0 - jaccard_dist, 3)

    # 3. Hiyerarşik Kümeleme sırası (Cosine mesafesi, average linkage)
    Z = linkage(pdist(combined_profile.values, metric="cosine"), method="average")
    dendro_order = [int(i) for i in leaves_list(Z)]

    # 4. K-Means (k=3) kümeleme
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(combined_profile.values)
    cluster_names = {}
    for cid in range(3):
        members = [CUISINE_TR[CUISINE_ORDER[i]] for i, lbl in enumerate(cluster_labels) if lbl == cid]
        cluster_names[cid] = f"Küme {cid + 1} ({', '.join(members)})"

    # Mutfak detayları
    valid_ings = [i for i in all_ingredients if i not in STOP_INGREDIENTS]
    mean_other = ing_freq[valid_ings].mean(axis=0)

    cuisines_payload = []
    for idx, c in enumerate(CUISINE_ORDER):
        top_series = ing_freq.loc[c].sort_values(ascending=False).head(10)
        top_list = [[k, round(float(v), 3)] for k, v in top_series.items()]

        # Ayırt edicilik skoru: mutfaktaki oran - diğer mutfakların ortalaması
        diff_series = (ing_freq.loc[c, valid_ings] - mean_other).sort_values(ascending=False).head(6)
        dist_list = [[k, round(float(ing_freq.loc[c, k]), 3)] for k in diff_series.index]

        cuisines_payload.append({
            "id": c,
            "tr": CUISINE_TR[c],
            "clusterId": int(cluster_labels[idx]),
            "clusterName": cluster_names[int(cluster_labels[idx])],
            "top": top_list,
            "dist": dist_list,
            "avgIng": avg_ings[c],
            "ex": examples[c],
        })

    # İkili karşılaştırmalar
    pairs_payload = {}
    for i in range(n_cuisines):
        for j in range(i + 1, n_cuisines):
            ca, cb = CUISINE_ORDER[i], CUISINE_ORDER[j]
            fa, fb = ing_freq.loc[ca, valid_ings], ing_freq.loc[cb, valid_ings]

            # Ortak en güçlü malzemeler (minimum frekansa göre sıralı)
            min_both = np.minimum(fa, fb)
            sh_keys = min_both[min_both > 0.05].sort_values(ascending=False).head(7).index
            sh_list = [[k, round(float(fa[k]), 3), round(float(fb[k]), 3)] for k in sh_keys]

            # A'ya özgün ve B'ye özgün malzemeler
            ua_keys = (fa - fb).sort_values(ascending=False).head(4).index
            ua_list = [[k, round(float(fa[k]), 3), round(float(fb[k]), 3)] for k in ua_keys]

            ub_keys = (fb - fa).sort_values(ascending=False).head(4).index
            ub_list = [[k, round(float(fb[k]), 3), round(float(fa[k]), 3)] for k in ub_keys]

            # Ortak pişirme yöntemleri
            ma, mb = met_freq.loc[ca], met_freq.loc[cb]
            m_keys = np.minimum(ma, mb).sort_values(ascending=False).head(4).index
            m_list = [[k, round(float(ma[k]), 3), round(float(mb[k]), 3)] for k in m_keys if ma[k] > 0 or mb[k] > 0]

            pairs_payload[f"{i}-{j}"] = {
                "sh": sh_list,
                "ua": ua_list,
                "ub": ub_list,
                "m": m_list,
            }

    payload = {
        "meta": {
            "totalRecipes": int(len(df)),
            "perCuisine": int(len(df) // n_cuisines),
            "kmeansK": 3,
            "figures": {
                "dendrogram": "reports/figures/dendrogram.png",
                "heatmapCosine": "reports/figures/heatmap_cosine.png",
                "heatmapJaccard": "reports/figures/heatmap_jaccard.png",
                "kmeansElbow": "reports/figures/kmeans_elbow.png",
            },
        },
        "cuisines": cuisines_payload,
        "simCosine": sim_cosine.tolist(),
        "simJaccard": sim_jaccard.tolist(),
        "order": dendro_order,
        "pairs": pairs_payload,
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"JSON çıktısı kaydedildi: {JSON_OUT.relative_to(PROJECT_DIR)}")

    # index.html içindeki gömülü fallback verisini de otomatik güncelle
    if HTML_FILE.exists():
        html_text = HTML_FILE.read_text(encoding="utf-8")
        new_blob = f"const FALLBACK_D = {json.dumps(payload, ensure_ascii=False)};"
        updated_html, count = re.subn(
            r"const FALLBACK_D\s*=\s*\{.*?\};",
            lambda _: new_blob,
            html_text,
            count=1,
            flags=re.DOTALL,
        )
        if count:
            HTML_FILE.write_text(updated_html, encoding="utf-8")
            print("index.html içindeki gömülü veri otomatik güncellendi.")


if __name__ == "__main__":
    main()