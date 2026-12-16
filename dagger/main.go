// Training and deployment pipeline for vial classifier
//
// Builds a python environment, downloads the data from the object store.
// Trains the model and returns the model artifacts.
package main

import (
	"context"
	"dagger/pipeline/internal/dagger"
	"dagger/pipeline/internal/helpers"
	"strconv"
)

// pythonImage const will be the base image for every container in this pipeline
// Will probably change it to python 3.13 because it looks like that is what Lasses validator needs.
const pythonImage = "python:3.13-slim"

// servingPort is for FastAPI pulic port.
const servingPort = 5001

type Pipeline struct {
	// The project source directory
	// +private
	Source *dagger.Directory
}

// New module for project source directory
func New(
	// The project source directory
	// +defaultPath="/"
	// +ignore=["*","!notebooks/requirements.txt", "!src/**", "!scripts/**"]
	source *dagger.Directory,
) *Pipeline {
	return &Pipeline{Source: source}
}

// Environment returs a Python container with the projects dependencies installed
func (m *Pipeline) Environment() *dagger.Container {
	return dag.Container().
		From(pythonImage).
		WithMountedCache("/root/.cache/pip", dag.CacheVolume("pip-cache")).
		WithWorkdir("/app").
		WithFile("/app/notebooks/requirements.txt", m.Source.File("notebooks/requirements.txt")).
		WithExec([]string{"pip", "install", "-r", "notebooks/requirements.txt"}).
		WithDirectory("/app", m.Source).
		WithEnvVariable("PYTHONPATH", "/app/src")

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

// Artifacts exports artifacts from Train to repo so it doesn't just exist in the container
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

// promote returns the container after deloyment has run
// the best model is promoted and exported to /app/models/model
func (m *Pipeline) promote(epochs int, minMacroF1 float64,
) *dagger.Container {
	return m.Validate(epochs, minMacroF1).
		WithExec([]string{"python", "scripts/deployment_cli.py", "deploy"})
}

// Deploy returns the validated MLflow model and validator pickle.
func (m *Pipeline) Deploy(
	// Number of training epochs
	// +default=10
	epochs int,
	// Minimum required macro F1 score
	// +default=0.8
	minMacroF1 float64,
) *dagger.Directory {

	promoted := m.promote(epochs, minMacroF1)

	return dag.Directory().
		WithDirectory(
			"mlflow",
			promoted.Directory("/app/models/model"),
		).
		WithFile(
			"validator/model.pkl",
			promoted.File("/app/artifacts/model.pkl"),
		)
}

// Image return the serving container, the exported model, the drift baseline
// and the serving code with FastAPI listing on port 5001
func (m *Pipeline) Image(
	//number of training epochs
	// +default=10
	epochs int,
	// minimum required macro F1 score
	// +default=0.8
	minMacroF1 float64,
) *dagger.Container {
	promoted := m.promote(epochs, minMacroF1)

	return m.Environment().
		WithDirectory("/app/models/model", promoted.Directory("/app/models/model")).
		WithFile("/app/artifacts/drift_baseline_stats.json", promoted.File("/app/artifacts/drift_baseline_stats.json")).
		WithExposedPort(servingPort).
		WithDefaultArgs([]string{"python", "scripts/deployment_cli.py", "serve"})
}

// Publish builds the serving image and pushes it to a container registry
// it also returns the published image reference
func (m *Pipeline) Publish(
	ctx context.Context,
	// Full image address
	address string,
	// Registry username
	username string,
	// Registry password or token
	password *dagger.Secret,
	// Registry host
	// +default="ghcr.io"
	registry string,
	// Number of default training epochs
	// +default=10
	epochs int,
	// Minimum required macro F1 score
	// +default=0.8
	minMacroF1 float64,
) (string, error) {
	return m.Image(epochs, minMacroF1).
		WithRegistryAuth(registry, username, password).
		Publish(ctx, address)
}
