import base64
import requests
import pandas as pd

from pathlib import Path

test_metadata = pd.read_csv(
    "data/test/metadata.csv"
)

sample_file = (
    test_metadata.iloc[0]["filename"]
)

print(sample_file)

with open(
    Path("data/test") / sample_file,
    "rb",
) as f:

    img_b64 = (
        base64.b64encode(
            f.read()
        ).decode()
    )

payload = {
    "instances": [img_b64]
}

response = requests.post(
    "http://127.0.0.1:8000/infer",
    json=payload,
    timeout=60,
)

print(response.status_code)

print(response.json())