import asyncio
import json
import os
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import requests
import uvicorn
from fastapi import FastAPI, Query, Request, Response

from src.config.paths import drift_baseline_stats_path, inference_log_path
from src.deployment.drift import (
    DRIFT_DEFAULT_DAYS,
    detect_drift,
    load_baseline_stats,
    load_inference_logs,
)

MODEL_PATH = os.getenv("MODEL_PATH", "models/model")
PORT = int(os.getenv("PORT", "5001"))
UPSTREAM_HOST = os.getenv("UPSTREAM_HOST", "127.0.0.1")
UPSTREAM_PORT = int(os.getenv("UPSTREAM_PORT", "5002"))

scoring_proc: subprocess.Popen | None = None


def _start_scoring_server() -> subprocess.Popen:
    env = os.environ.copy()
    interpreter_bin = os.path.dirname(os.path.abspath(sys.executable))
    env["PATH"] = os.pathsep.join([interpreter_bin, env.get("PATH", "")])
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mlflow",
            "models",
            "serve",
            "-m",
            MODEL_PATH,
            "-p",
            str(UPSTREAM_PORT),
            "--workers",
            "1",
            "--host",
            UPSTREAM_HOST,
            "--no-conda",
        ],
        env=env,
    )


def _wait_for_upstream(proc: subprocess.Popen, deadline: float) -> None:
    url = f"http://{UPSTREAM_HOST}:{UPSTREAM_PORT}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("Scoring subprocess exited prematurely")
        try:
            r = requests.get(url, timeout=2.0)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise TimeoutError("Scoring subprocess did not become healthy within 120s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global scoring_proc
    if os.getenv("SKIP_SCORING_SERVER") != "1":
        scoring_proc = _start_scoring_server()
        await asyncio.to_thread(_wait_for_upstream, scoring_proc, time.time() + 120)
    yield
    if scoring_proc is not None and scoring_proc.poll() is None:
        scoring_proc.terminate()
        scoring_proc.wait(timeout=10)


app = FastAPI(lifespan=lifespan, docs_url=None, openapi_url=None, redoc_url=None)


def _upstream_health() -> int | None:
    try:
        resp = requests.get(
            f"http://{UPSTREAM_HOST}:{UPSTREAM_PORT}/health", timeout=1.0
        )
        return resp.status_code
    except requests.RequestException:
        return None


@app.get("/health")
def health():
    if scoring_proc is not None and scoring_proc.poll() is not None:
        return Response(
            content='{"status": "error"}', status_code=503, media_type="application/json"
        )
    if _upstream_health() == 200:
        return Response(content='{"status": "ok"}', media_type="application/json")
    return Response(
        content='{"status": "loading"}', status_code=503, media_type="application/json"
    )


@app.get("/version")
def version():
    version_file = Path(MODEL_PATH) / "version.json"
    if version_file.exists():
        return json.loads(version_file.read_text())
    return {"model_version": "unknown", "trained_at": None}


@app.post("/invocations")
@app.post("/infer")
async def invocations(request: Request):
    body = await request.body()
    content_type = request.headers.get("content-type", "application/json")
    try:
        resp = await asyncio.to_thread(
            requests.post,
            f"http://{UPSTREAM_HOST}:{UPSTREAM_PORT}/invocations",
            data=body,
            headers={"Content-Type": content_type},
            timeout=300,
        )
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "application/json"),
        )
    except requests.RequestException as e:
        return Response(
            content=json.dumps({"status": "error", "detail": str(e)}),
            status_code=502,
            media_type="application/json",
        )


@app.get("/drift")
def drift(days: int = Query(default=DRIFT_DEFAULT_DAYS, ge=1)):
    logs = load_inference_logs(inference_log_path)
    baseline = load_baseline_stats(drift_baseline_stats_path)
    return detect_drift(logs, days=days, baseline_stats=baseline)


if __name__ == "__main__":
    uvicorn.run("src.deployment.serve:app", host="0.0.0.0", port=PORT)