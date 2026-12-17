"""Endpoint check for the served model.

It waits for the service, sends a real test image and calls /version and /drift.
It exist 0 when every check has passed and 1 otherwise... so a pipeline step can depend
on it. 

Run from the repo root (it reads data/test/):
    python scripts/test_predictions.py --url http://localhost:5001
"""

import argparse, base64, sys, time, requests 
from pathlib import Path
import pandas as pd

TEST_DIR = Path("data/test")

# notebook cell 22
def wait_for_health(base, attempts=120):
    """Waits until the service reports that it's ready
    Calls GET /health every 2 seconds max 120 times. The service will awnser 503 until the model loads
    And 200 when it is ready. This test will pass if that 200 comes within 120 attempts and it will fail
    if it doesn't
    """
    for attempt in range(attempts):
        try:
            r = requests.get(f"{base}/health", timeout=2)
            print(f"[{attempt}] /health -> {r.status_code} {r.text.strip()}")
            if r.status_code == 200:
                return True
        except requests.RequestException:
            print(f"[{attempt}] waiting for the API server...")
        time.sleep(2)
    print("FAIL: /health never returned 200")
    return False

# notebook cell 24
def check_prediction(base):
    """ Check that the service can classify an image.
    It sends the the first image of data/test as a base 64 to POST /invocations and POST /infer (an alias)
    Both POST must awnser 200 with a prediction of 0 or 1. If ther is a Null prediction it fails.
    It doesn't test if the prediction is corret, but just that the format is.
    """
    meta = pd.read_csv(TEST_DIR / "metadata.csv")
    sample, label = meta.iloc[0]["filename"], int(meta.iloc[0]["class"])
    img_b64 = base64.b64encode((TEST_DIR / sample).read_bytes()).decode()
 
    all_ok = True
    for path in ("/invocations", "/infer"):
        r = requests.post(f"{base}{path}", json={"instances": [img_b64]}, timeout=60)
        print(f"POST {path} with {sample} (label={label}) -> {r.status_code} {r.text.strip()}")
        pred = r.json().get("predictions", [None])[0] if r.ok else None
        if pred in (0, 1):
            print("  matches label" if pred == label else "  differs from label (info only)")
        else:
            print(f"FAIL: {path} did not return a prediction of 0 or 1")
            all_ok = False
    return all_ok

# endpoint defined in notebook cell 20
def check_version(base):
    """Checks that the service reports which model is serving
    Get /version returns the model version from MLflow registry and it's training time and such
    into a version.json file... Lasses monitoring platform watches for new deployments. So this test
    is to make sure the service is up with status code 200 and that there is a known model_version
    """
    r = requests.get(f"{base}/version", timeout=10)
    print("GET /version ->", r.status_code, r.text.strip())
    if r.status_code == 200 and r.json().get("model_version") != "unknown":
        return True
    print("FAIL: /version is not 200 or the model version is unknown")
    return False
 
 
# notebook cell 27
def check_drift(base):
    """ Checks that the drift endpoint awnsers with a drift report
    Get /drift compares a logged predictions with the basline from training. So it checks 
    if drift is responding with code 200 and that the awnser is a drift report. It doesn't test
    wether or not there is drift, just that the detection service is responing. 
    """
    r = requests.get(f"{base}/drift", timeout=60)
    print("GET /drift ->", r.status_code, r.text.strip())
    if r.status_code == 200 and "overall_drift_detected" in r.json():
        return True
    print("FAIL: /drift is not 200 or has no overall_drift_detected")
    return False
 
 
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:5001")
    base = p.parse_args().url.rstrip("/")
 
    ok = (
        wait_for_health(base)
        and check_prediction(base)
        and check_version(base)
        and check_drift(base)
    )
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
 
