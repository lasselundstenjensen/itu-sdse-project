#Test the Endpoint and Drift Demo

import base64
from pathlib import Path
from pprint import pprint
import pandas as pd
import requests
from ..config.constants import port, drift_default_days
from ..config.paths import test_data_dir, inference_log_path
from .drift_detection import load_inference_logs, load_baseline_stats, detect_drift


def main():
    # Test the endpoint
    test_metadata = pd.read_csv(Path(test_data_dir) / "metadata.csv")
    sample_file = test_metadata.iloc[0]["filename"]
    sample_label = int(test_metadata.iloc[0]["class"])
    print(f"Sample image: {sample_file} (label={sample_label})")

    with open(Path(test_data_dir) / sample_file, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()

    payload = {"instances": [img_b64]}

    r = requests.post(f"http://localhost:{port}/infer", json=payload, timeout=60)
    print("POST /infer ->", r.status_code)
    pprint(r.json())

    print("GET /version ->", requests.get(f"http://localhost:{port}/version").json())
    print("GET /health  ->", requests.get(f"http://localhost:{port}/health").json())

    # Drift
    logs = load_inference_logs(inference_log_path)
    print(f"Logged requests: {len(logs)}")
    pprint(logs[-3:])

    baseline = load_baseline_stats()
    drift_results = detect_drift(logs, days=drift_default_days, baseline_stats=baseline)
    print("\nDrift check results:")
    pprint(drift_results)

    if drift_results["overall_drift_detected"]:
        print("\n!! Drift detected - time to retrain and redeploy")
    else:
        print("\nNo drift detected")

    # The endpoint does the same check over HTTP
    print("\nGET /drift ->")
    pprint(requests.get(f"http://localhost:{port}/drift").json())


if __name__ == "__main__":
    main()