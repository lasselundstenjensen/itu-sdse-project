from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image

from vial_classifier.config import ProjectPaths
from typing import TypeAlias


from torch.utils.data import DataLoader, Dataset

from vial_classifier.config import ImageConfig, TrainingConfig
from vial_classifier.data.transforms import define_transforms


def load_image_dataset(paths: ProjectPaths) -> list[tuple[Path, int]]:
    """Load (image_path, label) pairs from the raw images and the metadata."""
    print(f"Loading image dataset from {paths.image_data_dir}")
    print(f"Using metadata from {paths.metadata_path}")

    if not paths.metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found at {paths.metadata_path}"
        )

    metadata = pd.read_csv(paths.metadata_path)
    print(f"Metadata loaded. Total entries: {len(metadata)}")

    image_dataset = []
    missing_files = []

    for _, row in metadata.iterrows():
        filename = row["filename"]
        label = int(row["class"])
        image_path = paths.image_data_dir / filename

        if image_path.exists():
            image_dataset.append((image_path, label))
        else:
            missing_files.append(filename)

    print(f"Loaded {len(image_dataset)} valid images with labels")
    if missing_files:
        print(f"Warning: {len(missing_files)} image files not found")

    return image_dataset

ImageRecord: TypeAlias = tuple[Path, int]


class GlassVialDataset(Dataset):
    """Load vial images and labels, applying an optional transform."""

    def __init__(
        self,
        records: list[ImageRecord],
        transform=None,
    ) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        image_path, label = self.records[idx]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def split_dataset(
    image_dataset: list[ImageRecord],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> tuple[list[ImageRecord], list[ImageRecord], list[ImageRecord]]:
    """Split a two-class dataset while preserving each class's proportions."""
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(ratio < 0 for ratio in ratios) or not np.isclose(sum(ratios), 1.0):
        raise ValueError("Train, validation, and test ratios must be non-negative and sum to 1.")

    rng = np.random.default_rng(random_state)
    records_by_class: dict[int, list[ImageRecord]] = {0: [], 1: []}

    for record in image_dataset:
        _, label = record
        if label not in records_by_class:
            raise ValueError(f"Unexpected label {label}; expected 0 or 1.")
        records_by_class[label].append(record)

    splits: list[list[ImageRecord]] = [[], [], []]

    for records in records_by_class.values():
        rng.shuffle(records)

        train_end = int(len(records) * train_ratio)
        val_end = train_end + int(len(records) * val_ratio)

        splits[0].extend(records[:train_end])
        splits[1].extend(records[train_end:val_end])
        splits[2].extend(records[val_end:])

    for split in splits:
        rng.shuffle(split)

    return splits[0], splits[1], splits[2]


def create_dataloaders(
    train_records: list[ImageRecord],
    val_records: list[ImageRecord],
    test_records: list[ImageRecord],
    *,
    image_config: ImageConfig,
    training_config: TrainingConfig,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create loaders using training augmentation and shared eval preprocessing."""
    train_transform, eval_transform = define_transforms(image_config)

    train_data = GlassVialDataset(train_records, transform=train_transform)
    val_data = GlassVialDataset(val_records, transform=eval_transform)
    test_data = GlassVialDataset(test_records, transform=eval_transform)

    train_loader = DataLoader(
        train_data,
        batch_size=training_config.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, val_loader, test_loader
