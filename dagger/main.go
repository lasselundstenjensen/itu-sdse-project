// Pipeline for the vial classifier: runs the project's steps in containers.
//
// Each step is a Dagger function, so it runs the same way on a laptop
// (`dagger call <function>`) and in GitHub Actions.

package main

import (
	"context"

	"dagger/vial-pipeline/internal/dagger"
)

const (
	pythonImage = "python:3.13-slim"
	// Same versions as the reference run in docs/baseline.md. CPU wheels keep
	// the image small; training does not use a GPU.
	torchVersion       = "2.14.1"
	torchvisionVersion = "0.29.1"
	torchIndexURL      = "https://download.pytorch.org/whl/cpu"
)

type VialPipeline struct{}

// Run the pytest suite inside a Python container
func (m *VialPipeline) Test(
	ctx context.Context,
	// Project root. Defaults to the repository this module lives in.
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "**/*.egg-info", "data/images/raw", "data/test/*.jpg", "artifacts", "mlflow-state", "models"]
	source *dagger.Directory,
) (string, error) {
	return m.PythonEnv(source).
		WithExec([]string{"python", "-m", "pytest", "-v"}).
		Stdout(ctx)
}

// Train the model and return the artifacts directory (checkpoint, metrics, drift baseline)
//
// For now this executes the original training notebook, which downloads the
// data itself. Once the training code is refactored into the package, only
// the command below changes.
func (m *VialPipeline) Train(
	// Project root.
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "**/*.egg-info", "data/images/raw", "data/test/*.jpg", "artifacts", "mlflow-state", "models"]
	source *dagger.Directory,
) *dagger.Directory {
	return m.PythonEnv(source).
		WithExec([]string{"pip", "install", "nbconvert", "ipykernel"}).
		// .git is not copied into the container, and without it `dvc pull`
		// refuses to run, so the metadata CSVs would be missing.
		WithExec([]string{"dvc", "config", "--local", "core.no_scm", "true"}).
		WithExec([]string{
			"jupyter", "nbconvert", "--to", "notebook", "--execute",
			"--ExecutePreprocessor.timeout=-1",
			"--output-dir", "/tmp", "--output", "01_training_executed.ipynb",
			"notebooks/01_training.ipynb",
		}).
		Directory("/src/artifacts")
}

// Python container with the project's dependencies installed and the source mounted
func (m *VialPipeline) PythonEnv(
	// Project root.
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "**/*.egg-info", "data/images/raw", "data/test/*.jpg", "artifacts", "mlflow-state", "models"]
	source *dagger.Directory,
) *dagger.Container {
	return dag.Container().
		From(pythonImage).
		WithMountedCache("/root/.cache/pip", dag.CacheVolume("vial-pip")).
		WithExec([]string{
			"pip", "install",
			"torch==" + torchVersion,
			"torchvision==" + torchvisionVersion,
			"--index-url", torchIndexURL,
		}).
		// Dependencies come from pyproject.toml. Only that file is copied at this
		// point, so code changes don't invalidate the install layer. torch is
		// already installed above, so the pinned version is kept.
		WithFile("/src/pyproject.toml", source.File("pyproject.toml")).
		WithExec([]string{"sh", "-c",
			`python -c "import tomllib; print('\n'.join(tomllib.load(open('/src/pyproject.toml', 'rb'))['project']['dependencies']))" > /tmp/requirements.txt`,
		}).
		WithExec([]string{"pip", "install", "-r", "/tmp/requirements.txt", "pytest", "fastapi", "uvicorn", "httpx"}).
		WithDirectory("/src", source).
		WithWorkdir("/src").
		// The code is split between src/ (package) and the repo root (serving/),
		// so both go on the import path until the layout is unified.
		WithEnvVariable("PYTHONPATH", "/src/src:/src")
}

// Build the serving image from the Dockerfile and push it to GitHub Container Registry
func (m *VialPipeline) Publish(
	ctx context.Context,
	// Project root.
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "**/*.egg-info", "data/images/raw", "data/test/*.jpg", "artifacts", "mlflow-state", "models"]
	source *dagger.Directory,
	// Registry owner, lowercase (ghcr.io/<owner>/model-serve)
	owner string,
	// Image tag, for example the commit SHA
	tag string,
	// GitHub username used to log in to ghcr.io
	username string,
	// Token that is allowed to write packages
	token *dagger.Secret,
) (string, error) {
	address := "ghcr.io/" + owner + "/model-serve:" + tag
	return source.
		DockerBuild().
		WithRegistryAuth("ghcr.io", username, token).
		Publish(ctx, address)
}
