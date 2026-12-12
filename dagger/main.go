// Training pipeline for vial classifier
// Builds a python enviornment, downloads the data from the object store.
// Trains the model and returns the model artifacts.
package main

import (
	"dagger/pipeline/internal/dagger"
	"dagger/pipeline/internal/helpers"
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

// This is the Python container with the projects dependencies installed
func (m *Pipeline) Environment(
	//The projects source directory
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

// Container with the data downloaded and a model trained and logged to MLflow
func (m *Pipeline) Train(
	// The project source directory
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

// Below function exports artifacts from Train to repo so it doesn't just exist in the container
func (m *Pipeline) Artifacts(
	// The projects source directory
	// +defaultPath="/"
	// +ignore=["*", "!notebooks/requirements.txt", "!notebooks/src/**", "**/__pycache__"]
	source *dagger.Directory,
	// Number of training epochs
	// +default=10
	epochs int,
) *dagger.Directory {
	return m.Train(source, epochs).
		Directory("/app/artifacts")
}

// Runs the deployment stage and returns the exported serving model.
func (m *Pipeline) Deploy(
	// The projects source directory
	// +defaultPath="/"
	// +ignore=["*", "!notebooks/requirements.txt", "!notebooks/src/**", "**/__pycache__"]
	source *dagger.Directory,
	// Number of training epochs
	// +default=10
	epochs int,
) *dagger.Directory {
	return m.Train(source, epochs).
		WithExec([]string{"python", "notebooks/src/deployment_cli.py", "deploy"}).
		Directory("/app/models/model")
}
