"""Usage: python -m vial_classifier.data.fetch"""

from pathlib import Path

from vial_classifier.config import S3_BUCKET, S3_ENDPOINT
from vial_classifier.data.object_store import download_with_dvc, pull_data_from_dvc

METADATA_FILES = {
    "images/metadata.csv": Path("data/images/metadata.csv"),
    "test/metadata.csv": Path("data/test/metadata.csv"),
}

def main() -> None:
    for key, out_path in METADATA_FILES.items():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        download_with_dvc(f"{S3_ENDPOINT}/{S3_BUCKET}/{key}", out_path)
    pull_data_from_dvc()

if __name__ == "__main__":
    main()
