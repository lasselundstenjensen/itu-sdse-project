import subprocess
import time
import urllib.request
import urllib.error


def wait_for_server(
    host: str,
    port: int,
    max_attempts: int = 30,
) -> bool:

    for _ in range(max_attempts):

        try:

            with urllib.request.urlopen(
                f"http://{host}:{port}/health",
                timeout=1.0,
            ) as response:

                if response.status == 200:
                    return True

        except Exception:
            pass

        time.sleep(1)

    return False

def start_scoring_server(
    model_path: str,
    host: str = "127.0.0.1",
    port: int = 5001,
):

    proc = subprocess.Popen(
        [
            "mlflow",
            "models",
            "serve",
            "-m",
            model_path,
            "--host",
            host,
            "--port",
            str(port),
            "--no-conda",
        ]
    )

    success = wait_for_server(
        host,
        port,
    )

    if not success:

        proc.terminate()

        raise RuntimeError(
            "Scoring server failed to start"
        )

    return proc

def stop_scoring_server(
    proc,
):

    if proc is None:
        return

    if proc.poll() is None:
        proc.terminate()
