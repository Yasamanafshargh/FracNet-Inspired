
from pathlib import Path
import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split


# -------------------------
# 1. Paths
# -------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data" / "raw" / "FracAtlas"
CSV_PATH = DATA_DIR / "dataset.csv"

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "splits.csv"


# -------------------------
# 2. Load dataset
# -------------------------

df = pd.read_csv(CSV_PATH)

image_dir = DATA_DIR / "images"

if not image_dir.exists():
    image_dir = DATA_DIR / "Images"

image_files = []

for extension in ["*.jpg", "*.jpeg", "*.png"]:
    image_files.extend(image_dir.rglob(extension))

image_lookup = {
    path.name.lower(): path
    for path in image_files
}

df["image_path"] = df["image_id"].apply(
    lambda name: image_lookup.get(str(name).lower())
)

df = df.dropna(subset=["image_path"]).copy()

print("CSV images:", len(df))
print("Image files:", len(image_files))


# -------------------------
# 3. Find extra image files
# -------------------------

csv_names = set(df["image_id"].str.lower())

extra_files = [
    path for path in image_files
    if path.name.lower() not in csv_names
]

print("\nExtra image files:")
for path in extra_files:
    print(path.name)

print("Total extra files:", len(extra_files))


# -------------------------
# 4. Calculate image hashes
# -------------------------

def calculate_hash(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(8192), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


df["image_hash"] = df["image_path"].apply(
    calculate_hash
)


# -------------------------
# 5. Check duplicate images
# -------------------------

duplicate_mask = df.duplicated(
    subset="image_hash",
    keep="first"
)

duplicates = df[duplicate_mask]

print("\nExact duplicate rows:", len(duplicates))

if len(duplicates) > 0:
    print(
        duplicates[
            ["image_id", "fractured", "image_hash"]
        ].head(20)
    )


# Check whether identical images have conflicting labels
label_counts = df.groupby("image_hash")["fractured"].nunique()

conflicting_hashes = label_counts[
    label_counts > 1
].index

if len(conflicting_hashes) > 0:
    raise ValueError(
        "Identical images have conflicting labels. "
        "Review these records before splitting."
    )


# Keep one copy of each exact image
df = df.drop_duplicates(
    subset="image_hash",
    keep="first"
).copy()

print("\nRows after exact duplicate removal:", len(df))


# -------------------------
# 6. Stratified train/val/test split
# -------------------------

# First: 70% train, 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["fractured"]
)

# Then: split temporary set into 15% val, 15% test
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["fractured"]
)

train_df["split"] = "train"
val_df["split"] = "validation"
test_df["split"] = "test"

final_df = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)

# Save relative paths for portability
final_df["image_path"] = final_df["image_path"].apply(
    lambda path: str(
        Path(path).relative_to(PROJECT_DIR)
    )
)

final_df.to_csv(OUTPUT_CSV, index=False)


# -------------------------
# 7. Print split statistics
# -------------------------

print("\nSplit sizes:")
print(final_df["split"].value_counts())

print("\nClass distribution per split:")
print(
    pd.crosstab(
        final_df["split"],
        final_df["fractured"],
        normalize="index"
    ).round(3)
)

print("\nSaved split file:")
print(OUTPUT_CSV)
