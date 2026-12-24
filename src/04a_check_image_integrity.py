from pathlib import Path
import pandas as pd
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]
SPLITS_FILE = BASE_DIR / "data" / "processed" / "splits.csv"

df = pd.read_csv(SPLITS_FILE)

bad_images = []

print(f"Checking {len(df)} images...\n")

for index, row in df.iterrows():
    image_path = Path(row["image_path"])

    if not image_path.is_absolute():
        image_path = BASE_DIR / image_path

    try:
        with Image.open(image_path) as img:
            img.load()

    except Exception as e:
        bad_images.append({
            "index": index,
            "path": str(image_path),
            "error": str(e)
        })

print("\nIntegrity check completed.")
print(f"Total images: {len(df)}")
print(f"Corrupted images: {len(bad_images)}")

for item in bad_images:
    print("\nProblem found:")
    print("Index:", item["index"])
    print("Path:", item["path"])
    print("Error:", item["error"])