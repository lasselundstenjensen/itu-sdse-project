# Pharmaceutical vial classifier - MLOps pipeline


A CNN that classifies images of pharmaceutical vials as **clean (0)** or **defective (1)** made as an automated MLOps pipeline.

This repository is our solution to the [ITU BDS MLOPS'26 project (V2)](https://github.com/lasselundstenjensen/itu-sdse-project). 

We started from two Jupyter notebooks ($\color{#FF69B4}{\textbf{notebooks/01\_training.ipynb}}$ and $\color{#FF69B4}{\textbf{notebooks/02\_deployment.ipynb}}$) and restructured them into:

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


## Architecture

![Project architecture](./docs/project-architecture.png)

On every merge to $\color{#FF69B4}{\textbf{main}}$:

1. **GitHub Actions** starts the **Dagger pipeline** (Go), which runs everything in a clean Python 3.13 container: install-data-unit tests-train-export-model test.
2. The exported model is uploaded as workflow artifacts: $\color{#FF69B4}{\textbf{model}}$ (a single $\color{#FF69B4}{\textbf{model.pkl}}$) and $\color{#FF69B4}{\textbf{model-serving}}$ (the MLflow model folder).
3. The course model validator downloads the $\color{#FF69B4}{\textbf{model}}$ artifact and checks its predictions on known fixture images.
4. Only if validation passes, the deploy job builds the serving Docker image with the model baked in, pushes it to GitHub Container Registry (GHCR), updates the Azure Container App and smoke tests the live $\color{#FF69B4}{\textbf{/health}}$ endpoint.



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
| $\color{#FF69B4}{\textbf{01\_training}}$ cell 2 (configuration) | $\color{#FF69B4}{\textbf{config.py}}$ |
| $\color{#FF69B4}{\textbf{01\_training}}$ cells 9-13, 22-24 (download, load, dataset, DataLoaders) | $\color{#FF69B4}{\textbf{dataset.py}}$ |
| $\color{#FF69B4}{\textbf{01\_training}}$ cell 21 (transforms) | $\color{#FF69B4}{\textbf{features.py}}$ |
| $\color{#FF69B4}{\textbf{01\_training}}$ cell 26 (CNN) | $\color{#FF69B4}{\textbf{modeling/model.py}}$ |
| $\color{#FF69B4}{\textbf{01\_training}}$ cells 8, 17, 27-31 (MLflow, training, threshold, evaluation) | $\color{#FF69B4}{\textbf{modeling/train.py}}$ |
| $\color{#FF69B4}{\textbf{01\_training}}$ cell 33 (drift baseline) | $\color{#FF69B4}{\textbf{modeling/drift\_baseline.py}}$ |
| $\color{#FF69B4}{\textbf{01\_training}}$ cell 35 (logging wrapper) | $\color{#FF69B4}{\textbf{modeling/predict.py}}$ |
| $\color{#FF69B4}{\textbf{01\_training}}$ cell 39 (model registration) | $\color{#FF69B4}{\textbf{modeling/registry.py}}$ |
| $\color{#FF69B4}{\textbf{02\_deployment}}$ cells 5-15 (select, promote, export) | $\color{#FF69B4}{\textbf{modeling/export.py}}$ |
| $\color{#FF69B4}{\textbf{02\_deployment}}$ cells 17, 20 (FastAPI + scoring server) | $\color{#FF69B4}{\textbf{serving/app.py}}$ |
| $\color{#FF69B4}{\textbf{02\_deployment}}$ cell 19 (drift detection) | $\color{#FF69B4}{\textbf{serving/drift.py}}$ |

We kept the original code as close to the notebooks as possible. The changes were: hard-coded values moved to $\color{#FF69B4}{\textbf{config.py}}$, unused code removed, and a few bugs fixed ([Design decisions](#design-decisions-and-limitations)).

$\color{#FF69B4}{\textbf{data/}}$ keeps its original layout ($\color{#FF69B4}{\textbf{data/images}}$, $\color{#FF69B4}{\textbf{data/test}}$) instead of Cookiecutter's $\color{#FF69B4}{\textbf{raw/interim/processed}}$, because DVC already tracks the metadata there.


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

MLflow uses a local SQLite store in $\color{#FF69B4}{\textbf{mlflow-state/}}$, so no tracking server is needed. Browse the runs with:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow-state/mlflow.db
```

### Serve the model locally

```bash
python -m vial_classifier.serving.app        
curl localhost:5001/health                   
```

Or with Docker (after $\color{#FF69B4}{\textbf{export}}$):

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

The pipeline runs from a clean container (local outputs such as $\color{#FF69B4}{\textbf{.venv}}$, $\color{#FF69B4}{\textbf{mlflow-state}}$ and downloaded images are excluded), and copies the results back to the host:

| Output | Contents |
|---|---|
| $\color{#FF69B4}{\textbf{models/model.pkl}}$ | The trained model as one self-contained file (our code is pickled by value), as required by the course validator |
| $\color{#FF69B4}{\textbf{models/model/}}$ | The MLflow pyfunc model used for serving: $\color{#FF69B4}{\textbf{MLmodel}}$, $\color{#FF69B4}{\textbf{python\_model.pkl}}$, $\color{#FF69B4}{\textbf{code/}}$, $\color{#FF69B4}{\textbf{version.json}}$, $\color{#FF69B4}{\textbf{drift\_detection/drift\_baseline\_stats.json}}$ |
| $\color{#FF69B4}{\textbf{artifacts/}}$ | Training outputs: $\color{#FF69B4}{\textbf{vial\_cnn\_model.pth}}$, $\color{#FF69B4}{\textbf{model\_results.json}}$, $\color{#FF69B4}{\textbf{drift\_baseline\_stats.json}}$, $\color{#FF69B4}{\textbf{class\_names.json}}$, $\color{#FF69B4}{\textbf{image\_statistics.json}}$ |

### 2. GitHub Actions

Every push to $\color{#FF69B4}{\textbf{main}}$ (and every pull request) runs the **Train and validate model** workflow. It can also be started manually: **Actions-Train and validate model-Run workflow**.

When the run is finished, the artifacts are at the bottom of the run's **Summary** page:

| Artifact | Contents |
|---|---|
| $\color{#FF69B4}{\textbf{model}}$ | $\color{#FF69B4}{\textbf{model.pkl}}$ - checked by the course validator |
| $\color{#FF69B4}{\textbf{model-serving}}$ | The MLflow model folder - baked into the Docker image |
| $\color{#FF69B4}{\textbf{training-artifacts}}$ | Metrics, checkpoint and drift baseline |


## Dagger pipeline

$\color{#FF69B4}{\textbf{go/pipeline.go}}$ follows the structure from the course: one $\color{#FF69B4}{\textbf{Build}}$ function with a sequence of stages, run in a $\color{#FF69B4}{\textbf{python:3.13-bookworm}}$ container.

| Stage | Command | Why |
|---|---|---|
| 1. Install | CPU-only $\color{#FF69B4}{\textbf{torch==2.13.0}}$ + $\color{#FF69B4}{\textbf{pip install -e ".[dev]"}}$ | Same pinned versions as training and serving |
| 2. Data | $\color{#FF69B4}{\textbf{dvc pull}}$ + $\color{#FF69B4}{\textbf{python -m vial\_classifier.dataset}}$ | Versioned metadata, images from the object store |
| 3. Unit tests | $\color{#FF69B4}{\textbf{pytest}}$ | Fail fast before spending time on training |
| 4. Train | $\color{#FF69B4}{\textbf{python -m vial\_classifier.modeling.train}}$ | Fresh MLflow store inside the container |
| 5. Export | $\color{#FF69B4}{\textbf{python -m vial\_classifier.modeling.export}}$ | Produces $\color{#FF69B4}{\textbf{models/model}}$ and $\color{#FF69B4}{\textbf{models/model.pkl}}$ |
| 6. Model test | $\color{#FF69B4}{\textbf{pytest tests/test\_regression.py}}$ | The exported model must load and predict the held-out test images |

Finally the exported model and the training artifacts are copied back to the host with $\color{#FF69B4}{\textbf{Export}}$. Dagger caches every step, so re-runs only repeat what changed.


## GitHub workflows

| Workflow | Trigger | Jobs |
|---|---|---|
| $\color{#FF69B4}{\textbf{tests.yml}}$ - Unit tests | Pull requests to $\color{#FF69B4}{\textbf{main}}$ | Installs the package and runs $\color{#FF69B4}{\textbf{pytest}}$ (the regression test is skipped because no model has been exported) |
| $\color{#FF69B4}{\textbf{train.yml}}$ - Train and validate model | Push to $\color{#FF69B4}{\textbf{main}}$, pull requests, manual | train, validate, deploy |

$\color{#FF69B4}{\textbf{train.yml}}$ in detail:

- **train** runs the Dagger pipeline with $\color{#FF69B4}{\textbf{dagger/dagger-for-github}}$ ($\color{#FF69B4}{\textbf{workdir: go}}$, $\color{#FF69B4}{\textbf{verb: run}}$, $\color{#FF69B4}{\textbf{args: go run pipeline.go}}$, Dagger 0.21.10) and uploads the three artifacts with $\color{#FF69B4}{\textbf{actions/upload-artifact}}$.
- **validate** runs the [course model validator](https://github.com/lasselundstenjensen/itu-sdse-project-model-validator) on the $\color{#FF69B4}{\textbf{model}}$ artifact. It predicts two fixture images ($\color{#FF69B4}{\textbf{Clean\_151}}$ as "clean", $\color{#FF69B4}{\textbf{Glass\_039}}$ as "defective") and fails if a prediction is wrong.
- **deploy** runs only on $\color{#FF69B4}{\textbf{main}}$ and only if validation passed (see below).


## Deployment and endpoints

The deploy job:

1. downloads the $\color{#FF69B4}{\textbf{model-serving}}$ artifact into $\color{#FF69B4}{\textbf{models/model}}$
2. builds $\color{#FF69B4}{\textbf{docker/Dockerfile.model-serve}}$ and pushes it to $\color{#FF69B4}{\textbf{ghcr.io/smjaitu/model-serve:}\mathbf{\lt}\textbf{commit-sha}\mathbf{\gt}}$ (the tag is the commit SHA, so every image can be traced back to its code)
3. logs in to Azure with a service principal (secret $\color{#FF69B4}{\textbf{AZURE\_CREDENTIALS}}$) and runs $\color{#FF69B4}{\textbf{az containerapp update -{}-image ...}}$
4. smoke tests the live $\color{#FF69B4}{\textbf{/health}}$ and prints $\color{#FF69B4}{\textbf{/version}}$

The Container App was created once by hand from $\color{#FF69B4}{\textbf{infra/azure/app.yaml}}$ following $\color{#FF69B4}{\textbf{az\_setup.md}}$. It runs in Sweden Central, because our student subscription only allows a few regions. The endpoint is registered on the course monitoring platform as team $\color{#FF69B4}{\textbf{friendops}}$.

Inside the container, FastAPI listens on port 5001 and forwards predictions to an MLflow scoring server on port 5002.

| Endpoint | Method | Description |
|---|---|---|
| $\color{#FF69B4}{\textbf{/health}}$ | GET | $\color{#FF69B4}{\textbf{\{"status": "ok"\}}}$ when the model is loaded ($\color{#FF69B4}{\textbf{503}}$ while loading). Used by Azure's startup and liveness probes |
| $\color{#FF69B4}{\textbf{/invocations}}$ | POST | Prediction for a raw image ($\color{#FF69B4}{\textbf{Content-Type: image/jpeg}}$) or JSON $\color{#FF69B4}{\textbf{\{"instances": [}\mathbf{\lt}\textbf{base64 image}\mathbf{\gt}\textbf{, ...]\}}}$ |
| $\color{#FF69B4}{\textbf{/infer}}$ | POST | Alias of $\color{#FF69B4}{\textbf{/invocations}}$ |
| $\color{#FF69B4}{\textbf{/version}}$ | GET | Model version and training time of the served model |
| $\color{#FF69B4}{\textbf{/drift}}$ | GET | Drift report over the logged requests of the last $\color{#FF69B4}{\textbf{days}}$ days (default 7) |

Examples:

```bash
URL=https://vial-classifier.gentletree-9c61bda2.swedencentral.azurecontainerapps.io
curl $URL/health
curl $URL/version
curl -X POST $URL/invocations -H "Content-Type: image/jpeg" --data-binary @data/test/<image>.jpg
curl "$URL/drift?days=7"
```

### Drift detection

Every prediction is logged by $\color{#FF69B4}{\textbf{SimpleLoggingWrapper}}$ to $\color{#FF69B4}{\textbf{artifacts/inference\_log.json}}$ inside the container. $\color{#FF69B4}{\textbf{/drift}}$ compares the logged requests with a baseline computed on the validation set during training (shipped with the model in $\color{#FF69B4}{\textbf{drift\_detection/}}$):

- **Confidence drift** - KS test of the live confidence scores against the baseline (p < 0.05), or a mean shift of more than 0.1.
- **Class distribution drift** - KS test of the predicted classes against the baseline distribution.


## Data, artifacts and versioning

- **Data:** the two $\color{#FF69B4}{\textbf{metadata.csv}}$ files are versioned with DVC ($\color{#FF69B4}{\textbf{data/}\mathbf{\ast}\mathbf{\ast}\textbf{/}\mathbf{\ast}\textbf{.dvc}}$). The images themselves are downloaded from the course's public object store by $\color{#FF69B4}{\textbf{vial\_classifier.dataset}}$, and are gitignored.
- **Generated files** ($\color{#FF69B4}{\textbf{artifacts/}}$, $\color{#FF69B4}{\textbf{mlflow-state/}}$, $\color{#FF69B4}{\textbf{models/}\mathbf{\ast}}$, downloaded images) are never committed ($\color{#FF69B4}{\textbf{.gitignore}}$) and never copied into the Docker image ($\color{#FF69B4}{\textbf{.dockerignore}}$).
- **Model artifacts** are produced by the workflow and stored as GitHub Actions artifacts; the serving image is stored in GHCR, tagged with the commit SHA.
- **Dependencies** are pinned in $\color{#FF69B4}{\textbf{pyproject.toml}}$ to the versions given by the course, so every machine trains the same model.
- **Git workflow:** $\color{#FF69B4}{\textbf{main}}$ is protected and only changes through pull requests with one approval. Each step was developed on a short-lived branch ($\color{#FF69B4}{\textbf{feat/…}}$, $\color{#FF69B4}{\textbf{fix/…}}$, $\color{#FF69B4}{\textbf{ci/…}}$, $\color{#FF69B4}{\textbf{test/…}}$, $\color{#FF69B4}{\textbf{docs/…}}$) with small commits following the semantic commit format $\color{#FF69B4}{\textbf{type(scope): description}}$. We worked together on each step, with the responsible person committing and others listed as co-authors.


## Tests

| File | What it tests |
|---|---|
| $\color{#FF69B4}{\textbf{test\_config.py}}$ | Paths stay inside the project; split ratios sum to 1 |
| $\color{#FF69B4}{\textbf{test\_dataset.py}}$ | The split is stratified, complete without overlap, and deterministic |
| $\color{#FF69B4}{\textbf{test\_model.py}}$ | CNN output shape; transforms turn a 1600×768 image into 3×64×64 |
| $\color{#FF69B4}{\textbf{test\_train.py}}$ | Training loop, threshold tuning and evaluation run on synthetic data |
| $\color{#FF69B4}{\textbf{test\_model\_export.py}}$ | Drift baseline sections; the wrapper predicts raw image bytes and logs the request |
| $\color{#FF69B4}{\textbf{test\_serving.py}}$ | $\color{#FF69B4}{\textbf{/health}}$, $\color{#FF69B4}{\textbf{/version}}$ and payload conversion for $\color{#FF69B4}{\textbf{/invocations}}$ |
| $\color{#FF69B4}{\textbf{test\_drift.py}}$ | Drift detection logic and the $\color{#FF69B4}{\textbf{/drift}}$ endpoint |
| $\color{#FF69B4}{\textbf{test\_regression.py}}$ | The exported model loads like in serving and predicts the held-out test images |

Unit tests use synthetic data so they run in seconds without downloading data. The regression test uses the real exported model and is skipped until a model has been exported.


## Design decisions and limitations

- **Course validator.** The v2 validator expects one self-contained $\color{#FF69B4}{\textbf{model.pkl}}$. We export the served $\color{#FF69B4}{\textbf{SimpleLoggingWrapper}}$ with $\color{#FF69B4}{\textbf{cloudpickle}}$, with our package pickled by value, and upload it as the $\color{#FF69B4}{\textbf{model}}$ artifact. Deployment only happens if the validator passes.
- **DataLoader workers.** $\color{#FF69B4}{\textbf{num\_workers=2}}$, following the teaching team's fix, so the training matches the reference model used by the validator.
- **Decision threshold.** The served model uses threshold 0.5, as in the original notebook; the tuned threshold is logged in MLflow and saved in the checkpoint.
- **Drift baseline shipped with the model.** The export copies the baseline from the same training run as the served model, so $\color{#FF69B4}{\textbf{/drift}}$ always compares against the right baseline.
- **Relative inference log path.** The path is pickled with the model, so it is relative ($\color{#FF69B4}{\textbf{artifacts/inference\_log.json}}$) and works on any machine and in the container.
- **Two-step deploy setup.** The Container App was created manually once; after that every merge to $\color{#FF69B4}{\textbf{main}}$ deploys automatically.
- **Limitations:** the inference log lives inside the container and is reset on every redeploy. Drift is reported but does not trigger retraining automatically.


## Group members

| Name | GitHub | Main tasks |
|---|---|---|
| Emil Sander Korczak | EKorczakitu | Project skeleton, tests, Docker image, Azure setup |
| Radost Boyadzhieva | radostboyadzhieva | Data pipeline, FastAPI serving, GitHub workflows |
| Stella Boneva | stella-bnv | Model training, drift detection, deployment |
| Joakim Smidsgaard Andersen | smjaitu | Model export, Dagger pipeline, course validator |