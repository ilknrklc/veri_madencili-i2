"""Ön işleme: 7 Avrupa mutfağı için temiz ve dengeli veri seti.

Adımlar:
    1. Veriyi okuma
    2. Eksik / boş kayıtları ve tekrarları temizleme
    3. Mutfak etiketlerini standartlaştırma ("Italian Inspired" -> "Italian" vb.)
    4. Malzeme adlarını temizleme (bozuk adlar, tekil/çoğul)
    5. Pişirme yöntemlerini listeye çevirme
    6. 7 hedef mutfaktan yalnızca birine ait ve pişirme yöntemi olan tarifleri seçme
    7. Her mutfaktan eşit sayıda tarif örnekleme (en küçük mutfağın sayısı)
    8. Dosyaları kaydetme

Çalıştırma (proje klasöründe):
    python src/preprocess.py

Çıktılar:
    data/processed/european_recipes.csv          ana veri (random_state=42)
    data/processed/european_recipes_seed1.csv    kararlılık kontrolü için
    data/processed/european_recipes_seed7.csv    kararlılık kontrolü için
    data/processed/cuisine_distribution.csv      mutfak dağılım raporu
"""

import ast
import json
import re
from pathlib import Path

import pandas as pd


# ==================================================
# 1. AYARLAR
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_DIR / "data" / "raw" / "recipe_dataset.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "european_recipes.csv"
REPORT_FILE = OUTPUT_DIR / "cuisine_distribution.csv"

TARGET_CUISINES = [
    "Italian",
    "Spanish",
    "Greek",
    "French",
    "German",
    "British",
    "Irish",
]

RANDOM_STATE = 42
EXTRA_RANDOM_STATES = [1, 7]   # kararlılık kontrolü için ek örneklemler

# Aynı mutfağın farklı yazımları tek ada indirilir
CUISINE_MAPPING = {
    "U.S.": "American",
    "Tex Mex": "Tex-Mex",
    "Latin": "Latin American",
    "English": "British",
}

# Coğrafi bir yeri göstermeyen etiketler çıkarılır
NON_GEOGRAPHIC_CUISINES = {"World", "Fusion", "Copycat", "Authentic", "Kosher"}

# Birim alanında görülen ölçü kelimeleri (bunlar malzeme değildir)
MEASUREMENT_UNITS = {
    "", "cup", "cups", "teaspoon", "teaspoons", "tablespoon",
    "tablespoons", "pound", "pounds", "ounce", "ounces", "quart",
    "quarts", "pint", "pints", "gallon", "slice", "slices", "pinch",
    "dash", "dashes", "clove", "cloves", "large", "medium", "small",
    "fluid", "container", "jar", "can", "cans", "package", "packages",
    "bag", "bunch", "piece", "pieces", "peeled", "whole", "head",
    "sprig", "sprigs", "stalk", "stalks", "drops", "envelope", "packet",
}


# ==================================================
# 2. YARDIMCI FONKSİYONLAR
# ==================================================

def parse_list(value):
    """"['a', 'b']" biçimindeki metni Python listesine çevirir."""
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []
    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return []
    return parsed if isinstance(parsed, list) else []


def normalize_text(text):
    """Küçük harf, baş/son boşluk ve çoklu boşluk temizliği."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text.lower().strip())


# ---------- Mutfak etiketleri ----------

def normalize_cuisine_list(cuisines):
    """Etiketleri birleştirir, coğrafi olmayanları çıkarır, tekrarları siler."""
    result = []
    for cuisine in cuisines:
        if not isinstance(cuisine, str):
            continue
        cuisine = re.sub(r"\s*\bInspired$", "", cuisine.strip()).strip()   # "Italian Inspired" -> "Italian"
        cuisine = CUISINE_MAPPING.get(cuisine, cuisine)
        if cuisine and cuisine not in NON_GEOGRAPHIC_CUISINES and cuisine not in result:
            result.append(cuisine)
    return result


# ---------- Malzemeler ----------

def _recover_from_unit(unit):
    """Birim alanına malzeme adı yazılmışsa onu döndürür (ör. "oil")."""
    unit = normalize_text(unit)
    if unit in MEASUREMENT_UNITS or not re.fullmatch(r"[a-z][a-z -]*", unit):
        return ""
    return unit


def clean_ingredient(item):
    """Bir malzeme kaydından temiz malzeme adlarını üretir (liste döner)."""
    if not isinstance(item, dict):
        return []

    name = normalize_text(item.get("ingredient", ""))
    unit = normalize_text(item.get("unit", ""))
    results = []

    # "salt and black pepper to taste" satırında "salt" birim alanına düşmüş olabilir
    is_fragment = name in ("", "to taste") or re.match(r"^(and|or|&)\s", name) is not None
    if unit == "salt" and is_fragment:
        results.append("salt")

    # Kullanım notlarını sil
    name = re.sub(r"\s+to taste$", "", name)
    name = re.sub(r"^to taste$", "", name)
    name = re.sub(r"(^|\s+)for\s+.*$", "", name)          # "oil for frying"
    name = re.sub(r"\s+or as needed$", "", name)
    name = re.sub(r",?\s+divided$", "", name)

    # Baştaki bağlaç ve kap adlarını sil
    name = re.sub(r"^(and|or|&)\s+", "", name)
    name = re.sub(r"^(bottles?|cans?)\s+", "", name)
    name = re.sub(r"^deveined\s+", "", name)

    # "salt and black pepper" -> "salt" + "black pepper"
    match = re.fullmatch(r"(?:sea |kosher )?salt and (.*pepper)", name)
    if match:
        results.append("salt")
        name = match.group(1)
    if name == "pepper" and (unit == "salt" or "salt" in results):
        name = "black pepper"

    if name.startswith("-"):
        name = ""
    if not name and unit != "salt":
        name = _recover_from_unit(unit)

    name = normalize_text(name)
    if name:
        results.append(name)
    return results


def clean_ingredient_list(items):
    """Bir tarifin bütün malzemelerini temizler, tekrarları bir kez tutar."""
    cleaned = []
    for item in items:
        for name in clean_ingredient(item):
            if name not in cleaned:
                cleaned.append(name)
    return cleaned


def _singular_candidates(word):
    """Bir kelimenin olası tekil hallerini döndürür."""
    candidates = []
    if word.endswith("ies") and len(word) > 4:
        candidates.append(word[:-3] + "y")          # berries -> berry
    if word.endswith("oes"):
        candidates.append(word[:-2])                # tomatoes -> tomato
    if word.endswith("ves"):
        candidates += [word[:-3] + "f", word[:-3] + "fe"]   # leaves -> leaf
    if re.search(r"(ch|sh|s|x|z)es$", word):
        candidates.append(word[:-2])                # peaches -> peach
    if word.endswith("s") and not word.endswith("ss"):
        candidates.append(word[:-1])                # eggs -> egg
    return candidates


def build_singular_mapping(vocabulary):
    """Çoğul adı, tekil hali de veride varsa tekile eşler (eggs -> egg)."""
    vocabulary = set(vocabulary)
    mapping = {}
    for name in vocabulary:
        words = name.split(" ")
        for candidate in _singular_candidates(words[-1]):
            singular = " ".join(words[:-1] + [candidate])
            if singular != name and singular in vocabulary:
                mapping[name] = singular
                break
    return mapping


def apply_mapping(items, mapping):
    """Eşlemeyi uygular, tekrarları bir kez tutar."""
    result = []
    for name in items:
        name = mapping.get(name, name)
        if name not in result:
            result.append(name)
    return result


# ---------- Pişirme yöntemleri ----------

def clean_cooking_methods(value):
    """Pişirme yöntemlerini temiz listeye çevirir."""
    methods = []
    for method in parse_list(value):
        method = normalize_text(str(method)).replace("sauté", "saute")
        if method and method not in methods:
            methods.append(method)
    return methods


def find_single_target_cuisine(cuisines):
    """Tarif hedef mutfaklardan yalnızca birine aitse o mutfağı döndürür."""
    matched = [c for c in TARGET_CUISINES if c in cuisines]
    return matched[0] if len(matched) == 1 else None


# ==================================================
# 3. ANA AKIŞ
# ==================================================

def main():
    # ---------- Veri seti okuma ----------
    print("\n========== VERİ SETİ OKUMA ==========")
    df = pd.read_csv(INPUT_FILE, sep=";", encoding="cp1252", low_memory=False)
    df.columns = df.columns.str.strip()
    print("Başlangıç satır sayısı:", len(df))
    print("Sütun sayısı:", len(df.columns))

    for column in ["Name", "Cuisine", "Ingredients", "Cooking Methods"]:
        if column not in df.columns:
            raise ValueError(f"{column} sütunu bulunamadı!")

    # ---------- Eksik ve boş kayıtlar ----------
    print("\n========== EKSİK VERİ TEMİZLEME ==========")
    before = len(df)
    df = df.dropna(subset=["Name", "Cuisine", "Ingredients"]).copy()
    for column in ["Name", "Cuisine", "Ingredients"]:
        df = df[df[column].astype(str).str.strip() != ""]
    print("Silinen eksik kayıt:", before - len(df))

    # ---------- Tekrar eden satırlar ----------
    print("\n========== TEKRAR EDEN SATIRLAR ==========")
    before = len(df)
    df = df.drop_duplicates().copy()
    print("Silinen tekrar satır:", before - len(df))
    print("Kalan satır:", len(df))

    # ---------- Mutfak etiketleri ----------
    print("\n========== MUTFAK ETİKETLERİ ==========")
    df["Cuisine_List"] = df["Cuisine"].apply(parse_list).apply(normalize_cuisine_list)
    no_cuisine = (df["Cuisine_List"].str.len() == 0).sum()
    df = df[df["Cuisine_List"].str.len() > 0].copy()
    print("Mutfak etiketi olmayan (silindi):", no_cuisine)
    print("Kalan satır:", len(df))

    # ---------- Malzemeler ----------
    print("\n========== MALZEME TEMİZLEME ==========")
    df["Ingredient_List"] = df["Ingredients"].apply(parse_list).apply(clean_ingredient_list)
    vocabulary = {m for items in df["Ingredient_List"] for m in items}
    singular_mapping = build_singular_mapping(vocabulary)
    df["Ingredient_List"] = df["Ingredient_List"].apply(lambda items: apply_mapping(items, singular_mapping))
    df = df[df["Ingredient_List"].str.len() > 0].copy()
    print("Tekile çevrilen çoğul ad:", len(singular_mapping))
    print("Farklı malzeme sayısı:", len({m for items in df["Ingredient_List"] for m in items}))

    # ---------- Pişirme yöntemleri ----------
    print("\n========== PİŞİRME YÖNTEMLERİ ==========")
    df["Cooking_Method_List"] = df["Cooking Methods"].apply(clean_cooking_methods)
    print("Pişirme yöntemi boş tarif:", (df["Cooking_Method_List"].str.len() == 0).sum())

    # ---------- Hedef mutfaklar ----------
    print("\n========== AVRUPA MUTFAKLARI SAYIMI ==========")
    for cuisine in TARGET_CUISINES:
        print(f"{cuisine}: {df['Cuisine_List'].apply(lambda cs: cuisine in cs).sum()}")

    print("\n========== MUTFAK EŞLEŞTİRME ==========")
    df["Selected_Cuisine"] = df["Cuisine_List"].apply(find_single_target_cuisine)
    european_df = df[df["Selected_Cuisine"].notna()].copy()
    print("Tek bir hedef mutfağa ait tarif:", len(european_df))

    # Aynı tarif iki kez yüklenmiş olabilir (puan/tarih farklı, ad ve malzemeler aynı)
    before = len(european_df)
    european_df = european_df.drop_duplicates(subset=["Name", "Ingredients"]).copy()
    print("Aynı ad ve malzemeyle tekrar eden tarif (silindi):", before - len(european_df))

    # Analizde malzeme ve pişirme yöntemi birlikte kullanıldığı için
    # pişirme yöntemi olmayan tarifler çıkarılır
    before = len(european_df)
    european_df = european_df[european_df["Cooking_Method_List"].str.len() > 0].copy()
    print("Pişirme yöntemi olmayan tarif (silindi):", before - len(european_df))

    available = european_df["Selected_Cuisine"].value_counts().reindex(TARGET_CUISINES, fill_value=0)
    recipes_per_cuisine = int(available.min())          # en küçük mutfağın tarif sayısı
    print("\nMutfaklara göre kullanılabilir tarif sayıları:")
    print(available.to_string())
    print(f"\nHer mutfaktan seçilecek tarif: {recipes_per_cuisine} (en küçük mutfak: {available.idxmin()})")

    # ---------- Dağılım raporu ----------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = pd.DataFrame({
        "Cuisine": TARGET_CUISINES,
        "Available_Recipes": [int(available[c]) for c in TARGET_CUISINES],
        "Selected_Recipes": recipes_per_cuisine,
    })
    report.to_csv(REPORT_FILE, index=False, encoding="utf-8-sig")

    # ---------- Örnekleme ve kaydetme ----------
    keep_columns = ["Name", "Selected_Cuisine", "Cuisine", "Ingredient_List",
                    "Cooking_Method_List", "Ingredients", "Instructions", "Cooking Methods", "Implements"]
    keep_columns = [c for c in keep_columns if c in european_df.columns]

    for seed in [RANDOM_STATE] + EXTRA_RANDOM_STATES:
        sampled = (
            european_df.groupby("Selected_Cuisine", group_keys=False)
            .sample(n=recipes_per_cuisine, random_state=seed)
            .sample(frac=1, random_state=seed)            # satırları karıştır
            .reset_index(drop=True)
        )[keep_columns].copy()

        for column in ["Ingredient_List", "Cooking_Method_List"]:
            sampled[column] = sampled[column].apply(lambda v: json.dumps(v, ensure_ascii=False))

        path = OUTPUT_FILE if seed == RANDOM_STATE else OUTPUT_DIR / f"european_recipes_seed{seed}.csv"
        sampled.to_csv(path, sep=";", index=False, encoding="utf-8-sig")

        if seed == RANDOM_STATE:
            print("\n========== SON KONTROLLER ==========")
            print("Toplam tarif:", len(sampled))
            print("Toplam mutfak:", sampled["Selected_Cuisine"].nunique())
            print(sampled["Selected_Cuisine"].value_counts().to_string())
            print("Tekrarlanan tarif:", sampled.duplicated(subset=["Name", "Ingredients"]).sum())
        print("Kaydedildi:", path.relative_to(PROJECT_DIR))

    print("\n========== İŞLEM TAMAMLANDI ==========")
    print("Beklenen tarif:", recipes_per_cuisine * len(TARGET_CUISINES))


if __name__ == "__main__":
    main()
