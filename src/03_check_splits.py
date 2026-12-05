from pathlib import Path
import pandas as pd

# Project root
ROOT = Path(__file__).resolve().parent.parent

# Load split file
csv_path = ROOT / "data" / "processed" / "splits.csv"
df = pd.read_csv(csv_path)

print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

# Count samples in each split
print("\nNumber of images in each split:")
print(df["split"].value_counts())

# Class distribution
print("\nClass distribution:")
print(pd.crosstab(df["split"], df["fractured"]))

# Class distribution in percentage
print("\nClass distribution (%):")
print(
    pd.crosstab(
        df["split"],
        df["fractured"],
        normalize="index"
    ).round(3) * 100
)

# Check duplicate image IDs
print("\nDuplicate image IDs:", df["image_id"].duplicated().sum())

# Check missing image files
missing_files = []

for image_path in df["image_path"]:
    path = ROOT / image_path

    if not path.exists():
        missing_files.append(image_path)

print("Missing image files:", len(missing_files))

if missing_files:
    print("Examples of missing files:")
    print(missing_files[:5])

# Check whether each split contains both classes
print("\nClasses in each split:")
for split_name, group in df.groupby("split"):
    print(split_name, sorted(group["fractured"].unique()))