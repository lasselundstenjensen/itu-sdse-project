# Vial impurity classification - MLOps pipeline

ITU BDS MLOps 2026 exam project. A small CNN classifies images of pharmaceutical
vials as **clean (0)** or **defective (1)**; the model is trained, validated and
deployed to DigitalOcean App Platform by a Dagger (Go) pipeline orchestrated from
GitHub Actions.

- Assignment: [docs/TASK.md](docs/TASK.md)
- Dataset: [docs/pharmaceutical-vial-dataset.md](docs/pharmaceutical-vial-dataset.md)
- Original monolithic notebooks (reference only): [notebooks/](notebooks/)

> Work in progress - sections marked TODO are filled in as the pipeline lands.

## Project organization

Based on the [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) template.

```
├── .github/workflows
│   └── pipeline.yaml      <- GitHub Actions: `check` on pull requests, `run` (train + deploy) on main
├── Makefile               <- Convenience commands (`make data`, `make train`, `make test`, ...)
├── README.md
├── dagger.json            <- Dagger module definition (the pipeline lives in dagger/)
├── pyproject.toml         <- Package metadata, dependencies, ruff/pyright/pytest config
├── uv.lock                <- Locked dependency versions (uv)
├── dagger                 <- CI/CD pipeline in Go (Dagger)
│   ├── main.go            <- The Dagger API only: each function hands over to its subdomain
│   ├── checks             <- Lint, type check, Python and Go tests (what pull requests run)
│   ├── training           <- Training image, data download, training (notebook 01)
│   ├── promotion          <- Compare with Production, validate, decide whether to deploy (notebook 02)
│   ├── serving            <- Serving image
│   ├── smoke              <- Smoke tests of a serving image or a deployed app
│   ├── hosting            <- Publish to Azure Container Registry, deploy to Azure Container Apps
│   ├── azure              <- Azure login (GitHub OIDC), registry token, app update
│   ├── pipeline           <- The whole chain (`dagger call run`)
│   ├── config             <- Settings the packages share (images, paths, port)
│   └── tests              <- Go tests of the packages (go test)
├── data
│   └── raw
│       └── images
│           ├── train      <- 730 training images; metadata.csv is DVC-tracked
│           └── test       <- 10 held-out test images; metadata.csv is DVC-tracked
├── docker
│   ├── Dockerfile.train        <- Training image
│   └── Dockerfile.model-serve  <- Serving image (the pipeline adds the model)
├── docs                   <- Assignment, dataset documentation, diagrams
├── infra/azure            <- Azure setup guide and Container App spec
├── models                 <- Exported MLflow pyfunc model (models/model), not in git
├── notebooks              <- Original training/deployment notebooks (reference)
├── scripts                <- Pipeline steps: model comparison/promotion and model validation
├── tests                  <- pytest test suite (Python code)
└── vial_classifier        <- Source code
    ├── config.py          <- Paths, data source, hyperparameters, serving settings
    ├── dataset.py         <- Download images, Dataset class, stratified split, loaders
    ├── features.py        <- Image transforms and dataset statistics
    ├── modeling
    │   ├── model.py           <- SimpleCNN architecture
    │   ├── train.py           <- Training entry point (MLflow logging + registration)
    │   ├── evaluate.py        <- Test-set evaluation
    │   ├── drift_baseline.py  <- Baseline statistics for drift detection
    │   ├── wrapper.py         <- MLflow pyfunc serving wrapper (inference logging)
    │   ├── registry.py        <- Model selection, promotion and export to models/model
    │   └── predict.py         <- Batch inference with the exported model
    ├── monitoring
    │   └── drift.py       <- KS-test drift detection over the inference log
    └── serving
        ├── app.py             <- FastAPI app: /health, /invocations, /infer, /version, /drift
        └── check_endpoint.py  <- Manual check of a running endpoint
```

## Getting started

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync                # create .venv and install all dependencies (incl. dev tools)
make data              # dvc pull the metadata, then download the images
make train             # train the CNN, log to mlflow-state/
make export            # promote the best model and export it to models/model
make test              # run the test suite
make lint              # ruff format check + lint
```

On Linux (CI, Dagger, Docker) torch is installed from the CPU-only PyTorch index.

## Pipeline

GitHub Actions runs Dagger checks (Ruff, Pyright, Python tests and Go tests) on every
pull request and merge to `main`. The expensive training/comparison/deployment pipeline
runs only after a merged PR is labelled `train` or `hotfix`, or when manually started
from the Actions tab. Add the `train` label to a PR that changes model, data, training,
or deployment behaviour; use `hotfix` when a serving-code fix must be deployed even if
the model score does not improve.

## Deployment and monitoring

TODO: Docker image, GHCR, DigitalOcean App Platform, endpoints, drift-triggered retraining.
