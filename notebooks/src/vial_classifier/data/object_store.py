# src/vial_classifier/data/object_store.py

import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

from vial_classifier.config import S3_BUCKET, S3_ENDPOINT
# from dataclasses import dataclass


# @dataclass(frozen=True)
# class ObjectStoreConfig:
#     endpoint_url: str = "https://itudsip.hel1.your-objectstorage.com"
#     bucket: str = "data"


def _setup_s3_client():
    """Create a boto3 S3 client configured for the public object store."""
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id="",
        aws_secret_access_key="",
        config=Config(signature_version=UNSIGNED),
    )


def _download_file_with_boto3(s3_client, key, output_path):
    """Download a single file from S3 using boto3."""
    output_path = Path(output_path)
    if output_path.exists():
        return False

    try:
        s3_client.download_file(S3_BUCKET, key, str(output_path))
        return True
    except Exception as e:
        print(f"Failed to download {key}: {e}")
        return False


def _get_s3_key_from_url(url):
    """Extract the object key from an object-store URL."""
    return url.replace(f"{S3_ENDPOINT}/{S3_BUCKET}/", "")


def download_with_dvc(url, out_path):
    """Download a single file (DVC-compatible interface)."""
    s3_client = _setup_s3_client()
    out_path = Path(out_path)

    if out_path.exists():
        print(f"File {out_path} already exists, skipping download")
        return

    key = _get_s3_key_from_url(url)
    s3_client.download_file(S3_BUCKET, key, str(out_path))
    print(f"Downloaded {url} to {out_path}")


def download_files_from_metadata(metadata_path, output_dir, prefix=""):
    """Download all files listed in a metadata CSV from the object store."""
    s3_client = _setup_s3_client()
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    with open(metadata_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    downloaded_count = 0
    skipped_count = 0
    failed_count = 0

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {}

        for row in rows:
            filename = row["filename"]
            key = f"{prefix}{filename}"
            output_path = Path(output_dir) / filename
            future = executor.submit(
                _download_file_with_boto3,
                s3_client,
                key,
                output_path,
            )
            futures[future] = (key, output_path)

        for future in as_completed(futures):
            key, output_path = futures[future]

            if future.result():
                downloaded_count += 1
            elif output_path.exists():
                skipped_count += 1
            else:
                failed_count += 1

    print(
        f"Downloaded {downloaded_count} images, "
        f"skipped {skipped_count} existing, "
        f"failed {failed_count}"
    )


def pull_data_from_dvc():
    """Pull the training and test images listed in metadata from the object store."""
    download_files_from_metadata(
        "data/images/metadata.csv",
        "data/images/raw",
        "images/raw/",
    )
    download_files_from_metadata(
        "data/test/metadata.csv",
        "data/test",
        "test/",
    )
