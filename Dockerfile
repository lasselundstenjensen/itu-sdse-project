# Serving image for the vial classifier.
# Build context must contain the exported model (models/model) and the drift
# baseline (artifacts/drift_baseline_stats.json); the Dagger `image` function
# assembles that context, see dagger/main.go.
FROM python:3.13-slim
 
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
 
WORKDIR /app
 
# CPU-only PyTorch: the default Linux wheels bundle ~2 GB of CUDA libraries
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
 
COPY requirements.txt .
RUN pip install -r requirements.txt fastapi uvicorn
 
COPY pyproject.toml .
COPY src ./src
RUN pip install --no-deps .
 
# The model and drift baseline produced by the training pipeline
COPY models/model ./models/model
COPY artifacts/drift_baseline_stats.json ./artifacts/drift_baseline_stats.json
 
# Public port of the FastAPI app (the MLflow scoring server listens on 5002 internally)
EXPOSE 5001
 
CMD ["python", "-m", "vial_classifier.serve"]