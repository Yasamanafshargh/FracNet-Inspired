
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


# -------------------------
# 1. Dataset paths
# -------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "raw" / "FracAtlas"

csv_path = DATA_DIR / "dataset.csv"

if not csv_path.exists():
    matches = list(DATA_DIR.rglob("dataset.csv"))

    if not matches:
        raise FileNotFoundError(
            "dataset.csv was not found. "
            "Check the extracted FracAtlas folder."
        )

    csv_path = matches[0]
    DATA_DIR = csv_path.parent

print("Dataset directory:", DATA_DIR)
print("CSV file:", csv_path)


# -------------------------
# 2. Load labels
# -------------------------

df = pd.read_csv(csv_path)

print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())


# -------------------------
# 3. Check class balance
# -------------------------

if "fractured" not in df.columns:
    raise ValueError(
        "The CSV does not contain a 'fractured' column."
    )

class_counts = df["fractured"].value_counts().sort_index()

print("\nClass distribution:")
print(class_counts)

print("\nClass percentages:")
print(df["fractured"].value_counts(normalize=True))


# -------------------------
# 4. Find image files
# -------------------------

image_dir = DATA_DIR / "images"

if not image_dir.exists():
    image_dir = DATA_DIR / "Images"

if not image_dir.exists():
    raise FileNotFoundError(
        "Could not find the images folder."
    )

image_files = []

for extension in ["*.jpg", "*.jpeg", "*.png"]:
    image_files.extend(image_dir.rglob(extension))

print("\nNumber of image files:", len(image_files))


# Create image lookup using filename stem
image_lookup = {
    image_path.stem.lower(): image_path
    for image_path in image_files
}


# -------------------------
# 5. Match CSV rows to images
# -------------------------

if "image_id" not in df.columns:
    raise ValueError(
        "The CSV does not contain an 'image_id' column."
    )


def find_image(image_id):
    image_name = Path(str(image_id)).stem.lower()
    return image_lookup.get(image_name)


df["image_path"] = df["image_id"].apply(find_image)

missing_images = df["image_path"].isna().sum()

print("\nImages missing from CSV:", missing_images)

print(
    "Images successfully matched:",
    df["image_path"].notna().sum()
)


# -------------------------
# 6. Check duplicate IDs
# -------------------------

print(
    "\nDuplicate image IDs:",
    df["image_id"].duplicated().sum()
)


# -------------------------
# 7. Plot class distribution
# -------------------------

class_counts.plot(
    kind="bar",
    rot=0,
    title="FracAtlas Class Distribution"
)

plt.xlabel("Fractured (0 = No, 1 = Yes)")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.show()


# -------------------------
# 8. Display sample images
# -------------------------

valid_samples = df.dropna(subset=["image_path"])

sample_size = min(6, len(valid_samples))
samples = valid_samples.sample(
    n=sample_size,
    random_state=42
)

fig, axes = plt.subplots(
    2, 3,
    figsize=(12, 8)
)

axes = axes.flatten()

for ax in axes:
    ax.axis("off")

for ax, (_, row) in zip(axes, samples.iterrows()):
    image = Image.open(row["image_path"]).convert("RGB")

    label = (
        "Fractured"
        if row["fractured"] == 1
        else "Not Fractured"
    )

    ax.imshow(image, cmap="gray")
    ax.set_title(label)
    ax.axis("off")

plt.tight_layout()
plt.show()
