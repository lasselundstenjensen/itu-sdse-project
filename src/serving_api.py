import base64
import json
import urllib.request
import urllib.error

from pathlib import Path

from fastapi import FastAPI, Query, Request, Response

def to_mlflow_payload(body: bytes) -> bytes:
    """Turn a client request into the {"inputs": [...]} body MLflow expects.
 
    The model's predict() has a type hint, so MLflow only accepts the "inputs"
    key. Clients may instead send raw image bytes (the binary payload the brief
    asks for) or JSON with the "instances" key the notebook used.
    """
    try:
        payload = json.loads(body)
    except ValueError:
        # Not JSON: treat the body as one raw image
        return json.dumps({"inputs": [base64.b64encode(body).decode()]}).encode()
 
    if isinstance(payload, dict) and "instances" in payload and "inputs" not in payload:
        payload["inputs"] = payload.pop("instances")
 
    return json.dumps(payload).encode()

def create_app(model_path,upstream_host,upstream_port,scoring_proc_getter,drift_runner,drift_default_days,) -> FastAPI:
    
    app = FastAPI(
        docs_url=None,
        openapi_url=None,
        redoc_url=None,
    )

    @app.get("/")
    def root():
    
        return {
            "service": "vial-classifier",
            "status": "running",
            "endpoints": [
                "/health",
                "/version",
                "/drift",
                "/invocations",
            ]
        }

    def upstream_health():

        try:
            with urllib.request.urlopen(
                f"http://{upstream_host}:{upstream_port}/health",
                timeout=1.0,
            ) as resp:

                return resp.status

        except urllib.error.HTTPError as e:
            return e.code

        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
        ):
            return None

    @app.get("/health")
    def health():

        proc = scoring_proc_getter()

        if proc is not None and proc.poll() is not None:

            return Response(
                content='{"status":"error"}',
                status_code=503,
                media_type="application/json",
            )

        if upstream_health() == 200:

            return Response(
                content='{"status":"ok"}',
                media_type="application/json",
            )

        return Response(
            content='{"status":"loading"}',
            status_code=503,
            media_type="application/json",
        )

    @app.get("/version")
    def version():

        version_file = (
            Path(model_path)
            / "version.json"
        )

        if version_file.exists():

            with open(version_file) as f:
                return json.load(f)

        return {
            "model_version": "unknown",
            "trained_at": None,
        }

    @app.post("/invocations")
    @app.post("/infer")
    async def invocations(
        request: Request,
    ):

        body = await request.body()
        
        req = urllib.request.Request(
            f"http://{upstream_host}:{upstream_port}/invocations",
            data=to_mlflow_payload(body),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:

            with urllib.request.urlopen(
                req,
                timeout=300,
            ) as resp:

                return Response(
                    content=resp.read(),
                    status_code=resp.status,
                    media_type=resp.headers.get(
                        "content-type",
                        "application/json",
                    ),
                )

        except urllib.error.HTTPError as e:

            return Response(
                content=e.read(),
                status_code=e.code,
                media_type=e.headers.get(
                    "content-type",
                    "application/json",
                ),
            )

        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
        ) as e:

            return Response(
                content=(
                    f'{{"status":"error",'
                    f'"detail":"{e}"}}'
                ),
                status_code=502,
                media_type="application/json",
            )

    @app.get("/drift")
    def drift(
        days: int = Query(
            default=drift_default_days,
            ge=1,
        )
    ):

        return drift_runner(days)

    return app
