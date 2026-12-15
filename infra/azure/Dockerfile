FROM python:3.13-slim

WORKDIR /app

# Silence MLflow GitPython warning since git is not installed in slim images
ENV GIT_PYTHON_REFRESH=quiet \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install Python runtime dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code, exported MLflow model directory, and drift baseline
COPY src/ ./src/
COPY models/ ./models/
COPY artifacts/drift_baseline_stats.json ./artifacts/drift_baseline_stats.json

# Azure Container Apps ingress targets port 5001 (infra/azure/app.yaml)
EXPOSE 5001

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5001/health')" || exit 1

CMD ["uvicorn", "src.deployment.serve:app", "--host", "0.0.0.0", "--port", "5001"]
