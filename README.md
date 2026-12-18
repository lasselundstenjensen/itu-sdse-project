# Pharmaceutical vial classifier - MLOps pipeline


A CNN that classifies images of pharmaceutical vials as **clean (0)** or **defective (1)** made as an automated MLOps pipeline.

This repository is our solution to the [ITU BDS MLOPS'26 project (V2)](https://github.com/lasselundstenjensen/itu-sdse-project). 

We started from two Jupyter notebooks (`notebooks/01_training.ipynb` and `notebooks/02_deployment.ipynb`) and restructured them into:

- a Python package in the Cookiecutter Data Science layout
- a Dagger pipeline in Go that installs, downloads data, tests, trains, exports and re-tests the model
- GitHub Actions workflows that run the pipeline, upload the model artifact, run the course model validator and deploy
- a FastAPI service in a Docker image, hosted on Azure Container Apps.

**Live endpoint:** https://vial-classifier.gentletree-9c61bda2.swedencentral.azurecontainerapps.io


## Contents


1. [Architecture](#architecture)
2. [Project structure](#project-structure)
3. [How to run locally](#how-to-run-locally)
4. [How to generate the model artifacts](#how-to-generate-the-model-artifacts)
5. [Dagger pipeline](#dagger-pipeline)
6. [GitHub workflows](#github-workflows)
7. [Deployment and endpoints](#deployment-and-endpoints)
8. [Data, artifacts and versioning](#data-artifacts-and-versioning)
9. [Tests](#tests)
10. [Design decisions and limitations](#design-decisions-and-limitations)
11. [Group members](#group-members)
12. [Use of AI](#use-of-ai)


## Architecture

![Project architecture](./docs/project-architecture.png)

On every merge to `main`:

1. **GitHub Actions** starts the **Dagger pipeline** (Go), which runs everything in a clean Python 3.13 container: install-data-unit tests-train-export-model test.
2. The exported model is uploaded as workflow artifacts: `model` (a single `model.pkl`) and `model-serving` (the MLflow model folder).
3. The course model validator downloads the `model` artifact and checks its predictions on known fixture images.
4. Only if validation passes, the deploy job builds the serving Docker image with the model baked in, pushes it to GitHub Container Registry (GHCR), updates the Azure Container App and smoke tests the live `/health` endpoint.



## Project structure

```
├── .github/workflows/
│   ├── tests.yml               # unit tests on every pull request
│   └── train.yml               # train(Dagger)-validate-deploy
├── data/
│   ├── images/metadata.csv.dvc # DVC pointer to the training metadata (730 images)
│   └── test/metadata.csv.dvc   # DVC pointer to the held-out test metadata (10 images)
├── docker/
│   └── Dockerfile.model-serve  # serving image: FastAPI + the exported model
├── docs/                       # architecture diagrams and dataset description
├── go/
│   ├── go.mod, go.sum          # Go module with the Dagger SDK (v0.21.10)
│   └── pipeline.go             # the Dagger pipeline
├── infra/azure/app.yaml        # Azure Container Apps spec (port 5001, /health probes)
├── models/                     # exported models (generated, not committed)
├── notebooks/                  # the original notebooks, kept for reference
├── tests/                      # pytest test suite
├── vial_classifier/            # the Python package
│   ├── config.py               # all paths and hyperparameters in one place
│   ├── dataset.py              # download images, load labels, stratified split, DataLoaders
│   ├── features.py             # image transforms (augmentation, normalisation)
│   ├── modeling/
│   │   ├── model.py            # SimpleCNN
│   │   ├── train.py            # training, threshold tuning, evaluation, MLflow logging (CLI)
│   │   ├── drift_baseline.py   # baseline statistics used by /drift
│   │   ├── predict.py          # SimpleLoggingWrapper (MLflow pyfunc model that logs requests)
│   │   ├── registry.py         # MLflow model registry (Staging)
│   │   └── export.py           # select best run, promote to Production, export (CLI)
│   └── serving/
│       ├── app.py              # FastAPI app: /health /version /invocations /infer /drift
│       └── drift.py            # KS-test based drift detection over the inference log
├── Makefile, LICENSE
└── pyproject.toml              # package metadata and pinned dependencies
```

### From notebook to Python files

| Notebook cells | Module |
|---|---|
| `01_training` cell 2 (configuration) | `config.py` |
| `01_training` cells 9-13, 22-24 (download, load, dataset, DataLoaders) | `dataset.py` |
| `01_training` cell 21 (transforms) | `features.py` |
| `01_training` cell 26 (CNN) | `modeling/model.py` |
| `01_training` cells 8, 17, 27-31 (MLflow, training, threshold, evaluation) | `modeling/train.py` |
| `01_training` cell 33 (drift baseline) | `modeling/drift_baseline.py` |
| `01_training` cell 35 (logging wrapper) | `modeling/predict.py` |
| `01_training` cell 39 (model registration) | `modeling/registry.py` |
| `02_deployment` cells 5-15 (select, promote, export) | `modeling/export.py` |
| `02_deployment` cells 17, 20 (FastAPI + scoring server) | `serving/app.py` |
| `02_deployment` cell 19 (drift detection) | `serving/drift.py` |

We kept the original code as close to the notebooks as possible. The changes were: hard-coded values moved to `config.py`, unused code removed, and a few bugs fixed ([Design decisions](#design-decisions-and-limitations)).

`data/` keeps its original layout (`data/images`, `data/test`) instead of Cookiecutter's `raw/interim/processed`, because DVC already tracks the metadata there.


## How to run locally

### Requirements

- Python 3.13 (we use [uv](https://docs.astral.sh/uv/))
- Docker (for the Dagger pipeline and the serving image)
- Go 1.27 and the Dagger CLI 0.21.10 (only for the Dagger pipeline)

### Setup

```bash
git clone git@github.com:smjaitu/itu-sdse-project.git
cd itu-sdse-project
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### Run the steps one by one

```bash
dvc pull                                    
python -m vial_classifier.dataset           
python -m vial_classifier.modeling.train     
python -m vial_classifier.modeling.export    
pytest                                       
```

MLflow uses a local SQLite store in `mlflow-state/`, so no tracking server is needed. Browse the runs with:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow-state/mlflow.db
```

### Serve the model locally

```bash
python -m vial_classifier.serving.app        
curl localhost:5001/health                   
```

Or with Docker (after `export`):

```bash
docker build -f docker/Dockerfile.model-serve -t model-serve:local .
docker run --rm -p 5001:5001 model-serve:local
```


## How to generate the model artifacts

There are two ways: locally with Dagger, or in GitHub Actions.

### 1. Locally with Dagger

```bash
cd go
dagger run go run pipeline.go
```

The pipeline runs from a clean container (local outputs such as `.venv`, `mlflow-state` and downloaded images are excluded), and copies the results back to the host:

| Output | Contents |
|---|---|
| `models/model.pkl` | The trained model as one self-contained file (our code is pickled by value), as required by the course validator |
| `models/model/` | The MLflow pyfunc model used for serving: `MLmodel`, `python_model.pkl`, `code/`, `version.json`, `drift_detection/drift_baseline_stats.json` |
| `artifacts/` | Training outputs: `vial_cnn_model.pth`, `model_results.json`, `drift_baseline_stats.json`, `class_names.json`, `image_statistics.json` |

### 2. GitHub Actions

Every push to `main` (and every pull request) runs the **Train and validate model** workflow. It can also be started manually: **Actions-Train and validate model-Run workflow**.

When the run is finished, the artifacts are at the bottom of the run's **Summary** page:

| Artifact | Contents |
|---|---|
| `model` | `model.pkl` - checked by the course validator |
| `model-serving` | The MLflow model folder - baked into the Docker image |
| `training-artifacts` | Metrics, checkpoint and drift baseline |


## Dagger pipeline

`go/pipeline.go` follows the structure from the course: one `Build` function with a sequence of stages, run in a `python:3.13-bookworm` container.

| Stage | Command | Why |
|---|---|---|
| 1. Install | CPU-only `torch==2.13.0` + `pip install -e ".[dev]"` | Same pinned versions as training and serving |
| 2. Data | `dvc pull` + `python -m vial_classifier.dataset` | Versioned metadata, images from the object store |
| 3. Unit tests | `pytest` | Fail fast before spending time on training |
| 4. Train | `python -m vial_classifier.modeling.train` | Fresh MLflow store inside the container |
| 5. Export | `python -m vial_classifier.modeling.export` | Produces `models/model` and `models/model.pkl` |
| 6. Model test | `pytest tests/test_regression.py` | The exported model must load and predict the held-out test images |

Finally the exported model and the training artifacts are copied back to the host with `Export`. Dagger caches every step, so re-runs only repeat what changed.


## GitHub workflows

| Workflow | Trigger | Jobs |
|---|---|---|
| `tests.yml` - Unit tests | Pull requests to `main` | Installs the package and runs `pytest` (the regression test is skipped because no model has been exported) |
| `train.yml` - Train and validate model | Push to `main`, pull requests, manual | train, validate, deploy |

`train.yml` in detail:

- **train** runs the Dagger pipeline with `dagger/dagger-for-github` (`workdir: go`, `verb: run`, `args: go run pipeline.go`, Dagger 0.21.10) and uploads the three artifacts with `actions/upload-artifact`.
- **validate** runs the [course model validator](https://github.com/lasselundstenjensen/itu-sdse-project-model-validator) on the `model` artifact. It predicts two fixture images (`Clean_151` as "clean", `Glass_039` as "defective") and fails if a prediction is wrong.
- **deploy** runs only on `main` and only if validation passed (see below).


## Deployment and endpoints

The deploy job:

1. downloads the `model-serving` artifact into `models/model`
2. builds `docker/Dockerfile.model-serve` and pushes it to `ghcr.io/smjaitu/model-serve:<commit-sha>` (the tag is the commit SHA, so every image can be traced back to its code)
3. logs in to Azure with a service principal (secret `AZURE_CREDENTIALS`) and runs `az containerapp update -{}-image ...`
4. smoke tests the live `/health` and prints `/version`

The Container App was created once by hand from `infra/azure/app.yaml` following `az_setup.md`. It runs in Sweden Central, because our student subscription only allows a few regions. The endpoint is registered on the course monitoring platform as team `friendops`.

Inside the container, FastAPI listens on port 5001 and forwards predictions to an MLflow scoring server on port 5002.

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | `\{"status": "ok"\}` when the model is loaded (`503` while loading). Used by Azure's startup and liveness probes |
| `/invocations` | POST | Prediction for a raw image (`Content-Type: image/jpeg`) or JSON `{"instances": [<base64 image>, ...]}`|
| `/infer` | POST | Alias of `/invocations` |
| `/version` | GET | Model version and training time of the served model |
| `/drift` | GET | Drift report over the logged requests of the last `days` days (default 7) |

Examples:

```bash
URL=https://vial-classifier.gentletree-9c61bda2.swedencentral.azurecontainerapps.io
curl $URL/health
curl $URL/version
curl -X POST $URL/invocations -H "Content-Type: image/jpeg" --data-binary @data/test/<image>.jpg
curl "$URL/drift?days=7"
```

### Drift detection

Every prediction is logged by `SimpleLoggingWrapper` to `artifacts/inference_log.json` inside the container. `/drift` compares the logged requests with a baseline computed on the validation set during training (shipped with the model in `drift_detection/`):

- **Confidence drift** - KS test of the live confidence scores against the baseline (p < 0.05), or a mean shift of more than 0.1.
- **Class distribution drift** - KS test of the predicted classes against the baseline distribution.


## Data, artifacts and versioning

- **Data:** the two `metadata.csv` files are versioned with DVC `data/**/*.dvc`. The images themselves are downloaded from the course's public object store by `vial_classifier.dataset`, and are gitignored.
- **Generated files** (`artifacts/`, `mlflow-state/`, `models/*`, downloaded images) are never committed (`.gitignore`) and never copied into the Docker image (`.dockerignore`).
- **Model artifacts** are produced by the workflow and stored as GitHub Actions artifacts; the serving image is stored in GHCR, tagged with the commit SHA.
- **Dependencies** are pinned in `pyproject.toml` to the versions given by the course, so every machine trains the same model.
- **Git workflow:** `main` is protected and only changes through pull requests with one approval. Each step was developed on a short-lived branch (`feat/…`, `fix/…`, `ci/…`, `test/…`, `docs/…`) with small commits following the semantic commit format `type(scope): description`. We worked together on each step, with the responsible person committing and others listed as co-authors.


## Tests

| File | What it tests |
|---|---|
| `test_config.py` | Paths stay inside the project; split ratios sum to 1 |
| `test_dataset.py` | The split is stratified, complete without overlap, and deterministic |
| `test_model.py` | CNN output shape; transforms turn a 1600×768 image into 3×64×64 |
| `test_train.py` | Training loop, threshold tuning and evaluation run on synthetic data |
| `test_model_export.py` | Drift baseline sections; the wrapper predicts raw image bytes and logs the request |
| `test_serving.py` | `/health`, `/version` and payload conversion for `/invocations` |
| `test_drift.py` | Drift detection logic and the `/drift` endpoint |
| `test_regression.py` | The exported model loads like in serving and predicts the held-out test images |

Unit tests use synthetic data so they run in seconds without downloading data. The regression test uses the real exported model and is skipped until a model has been exported.


## Design decisions and limitations

- **Course validator.** The v2 validator expects one self-contained `model.pkl`. We export the served `SimpleLoggingWrapper` with `cloudpickle`, with our package pickled by value, and upload it as the `model` artifact. Deployment only happens if the validator passes.
- **DataLoader workers.** `num_workers=2`, following the teaching team's fix, so the training matches the reference model used by the validator.
- **Decision threshold.** The served model uses threshold 0.5, as in the original notebook; the tuned threshold is logged in MLflow and saved in the checkpoint.
- **Drift baseline shipped with the model.** The export copies the baseline from the same training run as the served model, so `/drift` always compares against the right baseline.
- **Relative inference log path.** The path is pickled with the model, so it is relative (`artifacts/inference_log.json`) and works on any machine and in the container.
- **Two-step deploy setup.** The Container App was created manually once; after that every merge to `main` deploys automatically.
- **Limitations:** the inference log lives inside the container and is reset on every redeploy. Drift is reported but does not trigger retraining automatically.


## Group members

| Name | GitHub | Main tasks |
|---|---|---|
| Emil Sander Korczak | EKorczakitu | Project skeleton, tests, Docker image, Azure setup |
| Radost Boyadzhieva | radostboyadzhieva | Data pipeline, FastAPI serving, GitHub workflows |
| Stella Boneva | stella-bnv | Model training, drift detection, deployment |
| Joakim Smidsgaard Andersen | smjaitu | Model export, Dagger pipeline, course validator |

## Use of AI

We used Claude to split work into steps between group members, using our own code drafts to make the final code and configuration based on the original notebooks, helped us debug errors, and helped formatting our ReadME. 

All code was reviewed, run and tested by us, and committed from our own machines through pull requests reviewed by another group member.
