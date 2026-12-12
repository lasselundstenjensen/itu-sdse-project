// Training pipeline for vial classifier
// Builds a python enviornment, downloads the data from the object store.
// Trains the model and returns the model artifacts.
package main

import (
	"dagger/pipeline/internal/dagger"
	"dagger/pipeline/internal/helpers"
	"strconv"
)

type Pipeline struct{}

const objectStore = "https://itudsip.hel1.your-objectstorage.com/data"

// Below is a const that is actually a python script embedded in a string.
const fetchData = `
from vial_classifier.data.object_store import download_with_dvc, pull_data_from_dvc
download_with_dvc("` + objectStore + `/images/metadata.csv", "data/images/metadata.csv")
download_with_dvc("` + objectStore + `/test/metadata.csv", "data/test/metadata.csv")
pull_data_from_dvc()
`
const validateMetrics = `
import json, pathlib, sys

metrics_path = pathlib.Path("/app/artifacts/test_results.json")
min_macro_f1 = float(sys.argv[1])

if not metrics_path.is_file():
    print(f"Missing required metrics file: {metrics_path}", file=sys.stderr)
    sys.exit(1)

data = json.loads(metrics_path.read_text())
macro_f1 = float(data["classification_report"]["macro avg"]["f1-score"])

if macro_f1 < min_macro_f1:
    print(f"Validation failed: macro_f1={macro_f1} < required {min_macro_f1}", file=sys.stderr)
    sys.exit(1)

print(f"Validation passed: macro_f1={macro_f1} >= {min_macro_f1}")
`

// this is the Python container with the projects dependencies installed
func (m *Pipeline) Environment(
	// +defaultPath="/"
	// +ignore=["*","!notebooks/requirements.txt","!notebooks/src/**","**/__pycache__"]
	source *dagger.Directory,
) *dagger.Container {
	return dag.Container().
		From("python:3.14-slim").
		WithMountedCache("/root/.cache/pip", dag.CacheVolume("pip-cache")).
		WithWorkdir("/app").
		WithFile("/app/notebooks/requirements.txt", source.File("notebooks/requirements.txt")).
		WithExec([]string{"pip", "install", "-r", "notebooks/requirements.txt"}).
		WithDirectory("/app", source).
		WithEnvVariable("PYTHONPATH", "/app/notebooks/src")
}

func (m *Pipeline) Train(
	// +defaultPath="/"
	// +ignore=["*", "!notebooks/requirements.txt", "!notebooks/src/**", "**/__pycache__"]
	source *dagger.Directory,
	// Number of training epochs
	// +default=10
	epochs int,
) *dagger.Container {
	return m.Environment(source).
		WithExec([]string{"mkdir", "-p", "data/images/raw", "data/test"}).
		WithExec([]string{"python", "-c", fetchData}).
		//call to helpers
		WithExec(helpers.TrainArgs(epochs))
}

// validates test metrics against the minimum required threshold
func (m *Pipeline) Validate(
	// +defaultPath="/"
	// +ignore=["*", "!notebooks/requirements.txt", "!notebooks/src/**", "**/__pycache__"]
	source *dagger.Directory,
	// +default=10
	epochs int,
	// +default=0.8
	minMacroF1 float64,
) *dagger.Container {
	return m.Train(source, epochs).
		WithExec([]string{"python", "-c", validateMetrics, strconv.FormatFloat(minMacroF1, 'f', -1, 64)})
}

// returns validated artifacts
func (m *Pipeline) Artifacts(
	// +defaultPath="/"
	// +ignore=["*", "!notebooks/requirements.txt", "!notebooks/src/**", "**/__pycache__"]
	source *dagger.Directory,
	// +default=10
	epochs int,
	// Minimum required macro F1 score
	// +default=0.8
	minMacroF1 float64,
) *dagger.Directory {
	return m.Validate(source, epochs, minMacroF1).
		Directory("/app/artifacts")
}

// returns the exported serving model
func (m *Pipeline) Deploy(
	// +defaultPath="/"
	// +ignore=["*", "!notebooks/requirements.txt", "!notebooks/src/**", "**/__pycache__"]
	source *dagger.Directory,
	// Number of training epochs
	// +default=10
	epochs int,
	// +default=0.8
	minMacroF1 float64,
) *dagger.Directory {
	return m.Validate(source, epochs, minMacroF1).
		WithExec([]string{"python", "notebooks/src/deployment_cli.py", "deploy"}).
		Directory("/app/models/model")
}
