from collections import Counter
from pathlib import Path
from typing import Hashable, Iterable

import pandas as pd


def count_classes(labels: Iterable[Hashable]) -> dict[Hashable, int]:
    """Count how many times each class label occurs."""
    return dict(Counter(labels))


def count_classes_in_metadata(
    metadata_path: Path,
    class_column: str = "class_name",
) -> dict[Hashable, int]:
    """Read a metadata CSV and count values in its class column."""
    metadata_df = pd.read_csv(metadata_path)

    if class_column not in metadata_df.columns:
        raise ValueError(
            f"Column {class_column!r} not found in metadata file: {metadata_path}"
        )

    return count_classes(metadata_df[class_column].dropna())
