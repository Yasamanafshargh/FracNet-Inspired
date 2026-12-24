
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
FEATURE_DIR = BASE_DIR / "data" / "processed" / "features"

for split in ["train", "validation", "test"]:
    file_path = FEATURE_DIR / f"{split}_features.npz"
    data = np.load(file_path)

    X = data["features"]
    y = data["labels"]

    print(f"\n--- {split.upper()} ---")
    print("Features shape:", X.shape)
    print("Labels shape:", y.shape)

    print("Non-fractured:", np.sum(y == 0))
    print("Fractured:", np.sum(y == 1))

    print("NaN values:", np.isnan(X).sum())
    print("Infinite values:", np.isinf(X).sum())

    print("Feature mean:", X.mean())
    print("Feature std:", X.std())
