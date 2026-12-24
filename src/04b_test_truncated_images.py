from pathlib import Path
from PIL import Image, ImageFile

BASE_DIR = Path(__file__).resolve().parents[1]

samples = [
    BASE_DIR / "data/raw/FracAtlas/images/Non_fractured/IMG0004159.jpg",
    BASE_DIR / "data/raw/FracAtlas/images/Non_fractured/IMG0004252.jpg",
    BASE_DIR / "data/raw/FracAtlas/images/Non_fractured/IMG0004145.jpg",
]

output_dir = BASE_DIR / "data/processed/integrity_review"
output_dir.mkdir(parents=True, exist_ok=True)

# Allow Pillow to attempt decoding incomplete JPEG files
ImageFile.LOAD_TRUNCATED_IMAGES = True

for image_path in samples:
    try:
        with Image.open(image_path) as img:
            img.load()
            repaired = img.convert("RGB")

            output_path = output_dir / image_path.name
            repaired.save(output_path, format="JPEG", quality=95)

            print(f"Recovered: {image_path.name}")
            print(f"Original dimensions: {img.size}")
            print(f"Saved to: {output_path}\n")

    except Exception as e:
        print(f"Failed: {image_path.name}")
        print(e)