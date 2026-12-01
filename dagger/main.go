package main

import (
	"context"

	"dagger/itu-mlops-project/internal/dagger"
)

type ItuMlopsProject struct{}

// Base creates the Python environment for the MLOps pipeline.
func (m *ItuMlopsProject) Base(source *dagger.Directory) *dagger.Container {
	return dag.Container().
		From("python:3.13-slim").
		WithWorkdir("/app").
		WithEnvVariable("PYTHONUNBUFFERED", "1").
		WithEnvVariable("PYTHONDONTWRITEBYTECODE", "1").
		WithDirectory("/app", source, dagger.ContainerWithDirectoryOpts{
			Exclude: []string{
				".git",
				".env",
				".env.*",
				".venv",
				"__pycache__",
				".pytest_cache",
				"data/images/raw",
				"data/images/metadata.csv",
				"data/test/metadata.csv",
				"data/test/*.jpg",
				"data/test/*.png",
				"artifacts",
				"models",
				"mlflow-state",
				"output",
			},
		}).
		WithExec([]string{
			"python", "-m", "pip", "install", "--upgrade", "pip",
		}).
		WithExec([]string{
			"python", "-m", "pip", "install",
			"-r", "docker/requirements.txt",
			"-r", "requirements-dev.txt",
		})
}

// Train the CNN and return the artifacts and state needed by deployment.
func (m *ItuMlopsProject) Train(source *dagger.Directory) *dagger.Directory {
	container := m.Base(source).
		WithExec([]string{
			"dvc", "config", "--local", "core.no_scm", "true",
		}).
		WithExec([]string{
			"dvc", "pull",
		}).
		WithExec([]string{
			"python", "-m", "pytest", "-v", "tests",
		}).
		WithExec([]string{
			"python", "-m", "vial_classifier.modeling.train",
		})

	return dag.Directory().
		WithDirectory(
			"artifacts",
			container.Directory("/app/artifacts"),
		).
		WithDirectory(
			"mlflow-state",
			container.Directory("/app/mlflow-state"),
		).
		WithDirectory(
			"data/test",
			container.Directory("/app/data/test"),
		)
}

// Deploy the model represented by the training artifacts without retraining.
func (m *ItuMlopsProject) Deploy(
	source *dagger.Directory,
	trained *dagger.Directory,
) *dagger.Directory {
	container := m.Base(source).
		WithDirectory("/app/artifacts", trained.Directory("artifacts")).
		WithDirectory("/app/mlflow-state", trained.Directory("mlflow-state")).
		WithExec([]string{
			"python", "-m", "vial_classifier.modeling.deployment",
		})

	return dag.Directory().WithDirectory(
		"models/model",
		container.Directory("/app/models/model"),
	)
}

// Collect training artifacts, serving model and held-out test data.
func (m *ItuMlopsProject) CollectArtifacts(source *dagger.Directory) *dagger.Directory {
	trained := m.Train(source)
	deployed := m.Deploy(source, trained)

	return dag.Directory().
		WithDirectory(
			"artifacts",
			trained.Directory("artifacts"),
		).
		WithDirectory(
			"models/model",
			deployed.Directory("models/model"),
		).
		WithDirectory(
			"test-data",
			trained.Directory("data/test"),
		)
}

// Validate the exported model inside the Linux container.
func (m *ItuMlopsProject) ValidateModel(
	ctx context.Context,
	source *dagger.Directory,
	generated *dagger.Directory,
	testData *dagger.Directory,
) (string, error) {
	return m.Base(source).
		WithDirectory("/app/output", generated).
		WithDirectory("/app/data/test", testData).
		WithExec([]string{
			"python", "tests/validate_model.py",
		}).
		Stdout(ctx)
}
