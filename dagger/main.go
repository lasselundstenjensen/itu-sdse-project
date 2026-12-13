// Training and deployment pipeline for vial classifier
//
// Builds a python environment, downloads the data from the object store.
// Trains the model and returns the model artifacts.
package main

import (
	"dagger/pipeline/internal/dagger"
	"dagger/pipeline/internal/helpers"
	"strconv"
)

type Pipeline struct {
	// The project source directory
	// +private
	Source *dagger.Directory
}

// New module for project source directory
func New(
	// The project source directory
	// +defaultPath="/"
	// +ignore=["*","!notebooks/requirements.txt", "!notebooks/src/**", "**/__pycache__"]
	source *dagger.Directory,
) *Pipeline {
	return &Pipeline{Source: source}
}

// Environment returs a Python container with the projects dependencies installed
func (m *Pipeline) Environment() *dagger.Container {
	return dag.Container().
		From("python:3.14-slim").
		WithMountedCache("/root/.cache/pip", dag.CacheVolume("pip-cache")).
		WithWorkdir("/app").
		WithFile("/app/notebooks/requirements.txt", m.Source.File("notebooks/requirements.txt")).
		WithExec([]string{"pip", "install", "-r", "notebooks/requirements.txt"}).
		WithDirectory("/app", m.Source).
		WithEnvVariable("PYTHONPATH", "/app/notebooks/src")

}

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

// Train calls for data and trains via the train cli
func (m *Pipeline) Train(
	// Number of training epochs
	// +default=10
	epochs int,
) *dagger.Container {
	return m.Environment().
		WithExec([]string{"python", "-m", "vial_classifier.data.fetch"}).
		//call to helpers
		WithExec(helpers.TrainArgs(epochs))
}

// Validate checks the test metrics against the minimum required macro F1 score
func (m *Pipeline) Validate(
	// Number of training epochs
	// +default=10
	epochs int,
	// Minimum required macro F1 score
	// +default=0.8
	minMacroF1 float64,
) *dagger.Container {
	return m.Train(epochs).
		WithExec([]string{"python", "-c", validateMetrics, strconv.FormatFloat(minMacroF1, 'f', -1, 64)})
}

// Below function exports artifacts from Train to repo so it doesn't just exist in the container
func (m *Pipeline) Artifacts(
	// Number of training epochs
	// +default=10
	epochs int,
	// Minimum required macro F1 score
	// +default=0.8
	minMacroF1 float64,
) *dagger.Directory {
	return m.Validate(epochs, minMacroF1).Directory("/app/artifacts")
}

// returns the exported serving model
func (m *Pipeline) Deploy(
	// Number of training epochs
	// +default=10
	epochs int,
	// Minimum required macro F1 score
	// +default=0.8
	minMacroF1 float64,
) *dagger.Directory {
	return m.Validate(epochs, minMacroF1).
		WithExec([]string{"python", "notebooks/src/deployment_cli.py", "deploy"}).
		Directory("/app/models/model")
}
