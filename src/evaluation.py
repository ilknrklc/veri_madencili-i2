"""Karşılaştırma ve kararlılık (Adım 16).

1. Jaccard ve Cosine: 21 mutfak çiftini aynı sırayla mı diziyorlar? (Spearman)
2. K-Means ve hiyerarşik kümeleme: K-Means kümeleri, dendrogramdaki iki ana
   grupla (Kuzey/Batı Avrupa ve Akdeniz) ne kadar örtüşüyor? (saflık)
3. Kararlılık: farklı rastgele örneklemlerde (seed 1 ve 7) benzerlik sıralaması
   ve hiyerarşik gruplar değişiyor mu?

Girdi: similarity.py ve clustering.py çıktıları, kararlılık örneklemlerinin profilleri.
Çıktı: results/tables/method_comparison.csv

Çalıştırma (proje klasöründe):
    python src/evaluation.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster
from scipy.stats import spearmanr

from clustering import hierarchical
from cuisine_profiles import load_combined_profile
from similarity import cosine_matrix, jaccard_matrix, matrix_to_pairs


PROJECT_DIR = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_DIR / "results" / "tables"
CSV_OPTIONS = {"sep": ";", "encoding": "utf-8-sig"}
SEEDS = ["_seed1", "_seed7"]


def pair_values(matrix, name):
    return matrix_to_pairs(matrix, name).set_index(["mutfak_1", "mutfak_2"])[name]


def two_groups(profile):
    """Dendrogramı iki gruba kesip her mutfağın grubunu döndürür."""
    labels = fcluster(hierarchical(profile), 2, criterion="maxclust")
    groups = pd.Series(labels, index=profile.index)
    return {frozenset(groups[groups == g].index) for g in groups.unique()}


def main():
    rows = []
    profile = load_combined_profile()
    cos, jac = cosine_matrix(profile), jaccard_matrix(profile)

    # ---------- 1. Jaccard ve Cosine ----------
    print("========== 1. JACCARD VE COSINE ==========")
    c, j = pair_values(cos, "cosine"), pair_values(jac, "jaccard")
    j = j.reindex(c.index)
    rho = spearmanr(c.values, j.values).statistic
    top5 = len(set(c.nlargest(5).index) & set(j.nlargest(5).index))
    print(f"Spearman sıra korelasyonu (21 çift): {rho:.3f}")
    print(f"En benzer 5 çiftte ortak: {top5}/5")
    rows += [
        {"karsilastirma": "Jaccard - Cosine", "olcut": "Spearman sıra korelasyonu (21 mutfak çifti)",
         "deger": round(rho, 3)},
        {"karsilastirma": "Jaccard - Cosine", "olcut": "En benzer 5 çiftte ortak çift sayısı",
         "deger": top5},
    ]

    # ---------- 2. K-Means ve hiyerarşik ----------
    print("\n========== 2. K-MEANS VE HİYERARŞİK ==========")
    groups = two_groups(profile)
    group_of = {c: i for i, g in enumerate(sorted(groups, key=lambda s: sorted(s))) for c in g}
    group_names = {i: " + ".join(sorted(g)) for i, g in enumerate(sorted(groups, key=lambda s: sorted(s)))}
    assignments = pd.read_csv(TABLES_DIR / "cluster_assignments.csv", **CSV_OPTIONS)
    assignments["hiyerarsik_grup"] = assignments["Selected_Cuisine"].map(group_of).map(group_names)
    table = pd.crosstab(assignments["kume"], assignments["hiyerarsik_grup"])
    purity = table.max(axis=1).sum() / table.values.sum()
    print("K-Means kümesi x hiyerarşik grup:\n", table.to_string())
    print(f"Saflık (her kümede baskın grubun payı): {purity:.3f}  (rastgele beklenti ~0.57)")
    rows.append({"karsilastirma": "K-Means - Hiyerarşik",
                 "olcut": "Saflık: K-Means kümelerinin hiyerarşik 2 grupla örtüşmesi",
                 "deger": round(purity, 3)})

    # ---------- 3. Kararlılık ----------
    print("\n========== 3. KARARLILIK ==========")
    for seed in SEEDS:
        try:
            seed_profile = load_combined_profile(seed)
        except FileNotFoundError:
            print(f"{seed} profili bulunamadı, atlandı.")
            continue
        seed_cos = pair_values(cosine_matrix(seed_profile), "cosine").reindex(c.index)
        rho_seed = spearmanr(c.values, seed_cos.values).statistic
        same_groups = two_groups(seed_profile) == groups
        print(f"{seed}: Cosine sıralaması Spearman {rho_seed:.3f} | hiyerarşik 2 grup aynı mı: "
              f"{'evet' if same_groups else 'hayır'}")
        rows += [
            {"karsilastirma": f"Kararlılık ({seed.strip('_')})",
             "olcut": "Ana örneklemle Cosine sıralaması Spearman", "deger": round(rho_seed, 3)},
            {"karsilastirma": f"Kararlılık ({seed.strip('_')})",
             "olcut": "Hiyerarşik 2 grup ana örneklemle aynı mı", "deger": "evet" if same_groups else "hayır"},
        ]

    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "method_comparison.csv", index=False, **CSV_OPTIONS)
    print("\nKaydedildi: results/tables/method_comparison.csv")


if __name__ == "__main__":
    main()
