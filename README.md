## Vial Classification
This code trains, tests, serves, and deploys a model that classifies images of vials as either good or defective. See more about this project [here](https://github.com/lasselundstenjensen/itu-sdse-project).

## Endpoints
Our model is deployed at `https://mlops-itu-jtk.blackwater-3104733f.swedencentral.azurecontainerapps.io`

One can interact with it using these endpoints:

`[GET] /health` - returns `200 {"status": "ok"}` if the model is loaded

`[POST] /invocations` or `[POST] /infer` - predicts an image given a request body holding raw image data

`[GET] /drift` - returns information about model/data drift

`[GET] /version` - returns information about the model version

## Training the model locally
To train the model locally, follow these steps:
*  Clone the repository
* Install the latest version of Dagger
* run `dagger call -m ./ci train-and-export --src=. export --path=./models` in the root folder.
* Find the trained model in the `models` folder.


## FILE STRUCTURE
```
itu-sdse-project/
├── az_setup.md
├── ci                               # Contains the Dagger pipeline (main.go) as well as many other automatically generated files
│   ├── dagger.gen.go
│   ├── dagger.json
│   ├── go.mod
│   ├── go.sum
│   ├── internal
│   │   └── dagger
│   │       └── dagger.gen.go
│   ├── LICENSE
│   ├── main.go
│   └── README.md
├── data                            # Contains the dvc metadata for the image data
│   ├── images
│   │   └── metadata.csv.dvc
│   └── test
│       └── metadata.csv.dvc
├── docs
│   ├── diagrams.excalidraw
│   ├── pharmaceutical-vial-dataset.md
│   ├── project-architecture.png
│   ├── training-deploy.excalidraw
│   └── training-deploy.png
├── infra                           # Contains information about digitalocean and azure
│   ├── azure
│   │   ├── app.yaml
│   │   └── Dockerfile
│   └── digitalocean
│       └── app.yaml
├── Makefile
├── models
├── notebooks                       # Contains the unchanged notebooks
│   ├── 01_training.ipynb
│   ├── 02_deployment.ipynb
│   └── requirements.txt
├── pyproject.toml
├── README.md                       # You are currently reading me
├── references
├── reports
│   └── figures
├── requirements.txt
├── setup.cfg
├── src                             # Contains all the code to be run in the dagger workflow (except testing)
│   ├── config
│   │   ├── constants.py
│   │   ├── __init__.py
│   │   └── paths.py
│   ├── deployment
│   │   ├── drift.py
│   │   ├── __init__.py
│   │   ├── promote_and_export.py
│   │   └── serve.py
│   ├── README.md
│   ├── setup
│   │   ├── clean_artifacts.py
│   │   ├── __init__.py
│   │   ├── mlflow_setup.py
│   │   └── setup_files.py
│   └── training
│       ├── drift_baseline.py
│       ├── evaluate.py
│       ├── __init__.py
│       ├── load_dataset.py
│       ├── logging_wrapper.py
│       ├── model_training.py
│       ├── preprocessing.py
│       ├── read_data.py
│       ├── run_training.py
│       ├── training_helpers.py
│       └── tuning.py
└── tests                             # Contains the code for testing
    ├── __init__.py
    ├── test_api.py
    ├── test_data.py
    ├── test_drift.py
    └── test_promotion.py

```
