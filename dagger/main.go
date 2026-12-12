// Training and deployment pipeline for vial classifier
//
// Builds a python environment, downloads the data from the object store.
// Trains the model and returns the model artifacts.
package main

import (
	"dagger/pipeline/internal/dagger"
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

// Container with the data downloaded and a model trained and logged to MLflow
func (m *Pipeline) Train(
	// Number of training epochs
	// +default=10
	epochs int,
) *dagger.Container {
	return m.Environment().
		WithExec([]string{"python", "-m", "vial_classifier.data.fetch"}).
		WithExec([]string{"python", "-m", "vial_classifier.training.cli", "--num_epochs", strconv.Itoa(epochs)})
}

// Below function exports artifacts from Train to repo so it doesn't just exist in the container
func (m *Pipeline) Artifacts(
	// Number of training epochs
	// +default=10
	epochs int,
) *dagger.Directory {
	return m.Train(epochs).Directory("/app/artifacts")
}

// Runs the deployment stage and returns the exported serving model.
func (m *Pipeline) Deploy(
	// Number of training epochs
	// +default=10
	epochs int,
) *dagger.Directory {
	return m.Train(epochs).
		WithExec([]string{"python", "notebooks/src/deployment_cli.py", "deploy"}).
		Directory("/app/models/model")
}
