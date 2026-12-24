
import os
import numpy as np
import pandas as pd

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPLIT_FILE = os.path.join(
    BASE_DIR, "data", "processed", "splits.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "data", "processed", "features"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Dataset class
class FractureDataset(Dataset):

    def __init__(self, dataframe):
        self.dataframe = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image_path = os.path.join(
            BASE_DIR, row["image_path"]
        )

        image = Image.open(image_path).convert("RGB")
        image = transform(image)

        label = int(row["fractured"])

        return image, label


# Load pretrained MobileNetV2
print("Loading MobileNetV2...")

weights = models.MobileNet_V2_Weights.DEFAULT

model = models.mobilenet_v2(weights=weights)

# Remove the classification layer
model.classifier = torch.nn.Identity()

model = model.to(device)
model.eval()


# Load split information
df = pd.read_csv(SPLIT_FILE)

print("Dataset loaded:", len(df))


# Feature extraction
def extract_features(split_name):

    split_df = df[df["split"] == split_name].copy()

    dataset = FractureDataset(split_df)

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    all_features = []
    all_labels = []

    print(f"\nExtracting {split_name} features...")

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            features = model(images)

            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())

    X = np.concatenate(all_features, axis=0)
    y = np.concatenate(all_labels, axis=0)

    output_path = os.path.join(
        OUTPUT_DIR, f"{split_name}_features.npz"
    )

    np.savez_compressed(
        output_path,
        features=X,
        labels=y
    )

    print("Split:", split_name)
    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)
    print("Saved:", output_path)


# Extract features for all splits
for split in ["train", "validation", "test"]:
    extract_features(split)

print("\nFeature extraction completed!")

