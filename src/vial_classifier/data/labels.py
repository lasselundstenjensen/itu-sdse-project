import json
from pathlib import Path

CLASS_NAMES = {
    0: "good",
    1: "defective",
}


def save_class_names(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(CLASS_NAMES, f, indent=2)


def load_class_names(path: Path) -> dict[int, str]:
    with path.open("r", encoding="utf-8") as f:
        saved_names = json.load(f)

    return {int(class_id): name for class_id, name in saved_names.items()}
