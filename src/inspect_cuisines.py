import pandas as pd

INPUT_FILE = "data/raw/recipe_dataset.csv"

print("Veri seti okunuyor...")

df = pd.read_csv(
    INPUT_FILE,
    sep=";",
    encoding="latin1",
    low_memory=False
)

print("\nToplam satır:", len(df))

print("\n========== CUISINE SÜTUNU ==========")

print("\nİlk 30 farklı mutfak değeri:")

for value in df["Cuisine"].dropna().unique()[:30]:
    print(repr(value))

print("\n========== EN SIK GÖRÜLEN MUTFAKLAR ==========")

print(
    df["Cuisine"]
    .value_counts()
    .head(50)
    .to_string()
)

print("\n========== İLGİLİ SÜTUN BİLGİSİ ==========")

print("Cuisine veri tipi:", df["Cuisine"].dtype)
print("Eksik Cuisine sayısı:", df["Cuisine"].isna().sum())