package main

import (
	"context"
	"strings"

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

// Run the complete MLOps pipeline:
// retrieve data, test, train and export the serving model.
func (m *ItuMlopsProject) RunAll(source *dagger.Directory) *dagger.Container {
	return m.Base(source).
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
		}).
		WithExec([]string{
			"python", "-m", "vial_classifier.modeling.deployment",
		})
}

// Collect training artifacts, serving model and test data.
func (m *ItuMlopsProject) CollectArtifacts(source *dagger.Directory) *dagger.Directory {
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

// BuildModelImage builds the serving image using exported model artifacts.
func (m *ItuMlopsProject) BuildModelImage(
	source *dagger.Directory,
	generated *dagger.Directory,
) *dagger.Container {
	buildContext := dag.Directory().
		WithDirectory(".", source, dagger.DirectoryWithDirectoryOpts{
			Exclude: []string{
				".git",
				".venv",
				"data",
				"models",
				"artifacts",
				"mlflow-state",
				"output",
			},
		}).
		WithDirectory("models/model", generated.Directory("models/model")).
		WithFile(
			"artifacts/drift_baseline_stats.json",
			generated.File("artifacts/drift_baseline_stats.json"),
		)

	return buildContext.DockerBuild(dagger.DirectoryDockerBuildOpts{
		Dockerfile: "docker/Dockerfile.model-serve",
	})
}

// PublishModelImage builds and publishes the serving image to GHCR.
func (m *ItuMlopsProject) PublishModelImage(
	ctx context.Context,
	source *dagger.Directory,
	generated *dagger.Directory,
	imageName string,
	commitSha string,
	username string,
	token *dagger.Secret,
	latest bool,
) (string, error) {
	image := m.BuildModelImage(source, generated).
		WithRegistryAuth("ghcr.io", username, token)

	imageName = strings.ToLower(imageName)
	shaTag := imageName + ":sha-" + commitSha

	if _, err := image.Publish(ctx, shaTag); err != nil {
		return "", err
	}

	if latest {
		if _, err := image.Publish(ctx, imageName+":latest"); err != nil {
			return "", err
		}
	}

	return shaTag, nil
}
