package main

import (
	"context"

	"dagger/itu-mlops-project/internal/dagger"
)

type ItuMlopsProject struct{}

// Create the Python environment for the MLOps pipeline.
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

// Run the project's existing Python tests.
func (m *ItuMlopsProject) Test(
	ctx context.Context,
	source *dagger.Directory,
) (string, error) {
	return m.Base(source).
		WithExec([]string{
			"python", "-m", "pytest", "-v", "tests",
		}).
		Stdout(ctx)
}

// Train the CNN using the project's existing training module.
func (m *ItuMlopsProject) Train(
	source *dagger.Directory,
) *dagger.Container {
	return m.Base(source).
		WithExec([]string{
			"dvc", "config", "--local", "core.no_scm", "true",
		}).
		WithExec([]string{
			"python", "-m", "vial_classifier.modeling.train",
		})
}

// Train, select, promote and export the MLflow model.
func (m *ItuMlopsProject) ExportModel(
	source *dagger.Directory,
) *dagger.Container {
	return m.Train(source).
		WithExec([]string{
			"python", "-m", "vial_classifier.modeling.deployment",
		})
}

// Run tests, train the model and export the serving model.
func (m *ItuMlopsProject) RunAll(
	source *dagger.Directory,
) *dagger.Container {
	return m.Base(source).
		WithExec([]string{
			"python", "-m", "pytest", "-v", "tests",
		}).
		WithExec([]string{
			"dvc", "config", "--local", "core.no_scm", "true",
		}).
		WithExec([]string{
			"python", "-m", "vial_classifier.modeling.train",
		}).
		WithExec([]string{
			"python", "-m", "vial_classifier.modeling.deployment",
		})
}

// Collect training artifacts, serving model and test data from the same run.
func (m *ItuMlopsProject) CollectArtifacts(
	source *dagger.Directory,
) *dagger.Directory {
	container := m.RunAll(source)

	return dag.Directory().
		WithDirectory(
			"artifacts",
			container.Directory("/app/artifacts"),
		).
		WithDirectory(
			"models/model",
			container.Directory("/app/models/model"),
		).
		WithDirectory(
			"test-data",
			container.Directory("/app/data/test"),
		)
}

// Validate an exported model inside Linux.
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
