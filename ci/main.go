package pipeline

import (
	"context"
	"dagger/pipeline/internal/dagger"
	"encoding/json"
	"fmt"

	"dagger.io/dagger/core"
)

type Pipeline struct {
	// Image the build runs on.
	BaseImageAddress string

	// +private
	Source *dagger.Directory

	// The DVC pointer files (data/**/*.dvc). Loaded separately because .gitignore
	// ignores /data/, so Source never contains them.
	// +private
	DataPointers *dagger.Directory
}

type ReleaseResult struct {
	// The image reference of the published serving image.
	ImageRef string

	// The URL of the deployed Azure Web App, if deploy=true.
	DeployedUrl string

	ModelDirectory *dagger.Directory
}

// Constructor for a new Pipeline. Defines the base image and source directory.
func New(
	ws *dagger.Workspace,
	// +default="ghcr.io/astral-sh/uv:python3.13-trixie-slim"
	baseImageAddress string,
) *Pipeline {
	return &Pipeline{
		BaseImageAddress: baseImageAddress,
		Source: ws.Directory("/", dagger.WorkspaceDirectoryOpts{
			Gitignore: true,
			Include:   []string{"bsops_the_final/", "tests/", "requirements*.txt", "data/", ".dvc/", "scripts/", "infra/"},
			// .dvc/cache is NOT excluded: there is no DVC remote, the metadata CSVs live in the
			// cache committed to git, and `dvc pull` restores them from there.
			Exclude: []string{"**/__pycache__", "**/.pytest_cache", ".dvc/tmp", ".dvc/config.local"},
		}),
		DataPointers: ws.Directory("/", dagger.WorkspaceDirectoryOpts{
			Include: []string{"data/**/*.dvc"},
		}),
	}
}

// Base container for the pipeline. Installs dependencies from requirements.txt and sets the working directory to /src.
func (m *Pipeline) Container() *dagger.Container {
	return core.NewContainer().
		From(m.BaseImageAddress).
		WithDirectory("/src", m.Source, core.ContainerWithDirectoryOpts{
			Include: []string{"requirements*.txt"},
		}).
		WithWorkdir("/src").
		WithExec([]string{"uv", "pip", "install", "--system", "--no-cache", "-r", "requirements.txt"})
}

// Load data from DVC. Assumes that the data is stored in a DVC repository and that the DVC remote is configured.
func (m *Pipeline) LoadData() *dagger.Directory {
	container := m.Container().
		WithDirectory("/src/bsops_the_final", m.Source.Directory("bsops_the_final")).
		WithDirectory("/src/data", m.DataPointers.Directory("data")).
		WithDirectory("/src/.dvc", m.Source.Directory(".dvc")).
		WithExec([]string{"dvc", "config", "--local", "core.no_scm", "true"}).
		WithExec([]string{"dvc", "pull",
			"data/images/metadata.csv.dvc",
			"data/test/metadata.csv.dvc",
			"-v"}).
		WithExec([]string{"python", "-c", `
from bsops_the_final.data.loader import pull_data_from_dvc

pull_data_from_dvc(
    "data/images/metadata.csv",
    "data/images/raw",
    "data/test/metadata.csv",
    "data/test",
)
`})

	return container.Directory("/src/data")
}

// Train runs the training script on the data pulled by LoadData.
//
// Returns everything later stages need, laid out like the project root so it can be
// mounted straight at /src:
//   - mlflow-state/  MLflow tracking db + logged models (model selection, promotion, export)
//   - artifacts/     model_results.json (deployment) and drift_baseline_stats.json (serving)
func (m *Pipeline) Train(ctx context.Context) (*dagger.Directory, error) {
	dataDir := m.LoadData()

	ctr, err := m.Container().
		WithDirectory("/src/bsops_the_final", m.Source.Directory("bsops_the_final")).
		WithDirectory("/src/data", dataDir).
		WithExec([]string{"python", "-m", "bsops_the_final.train"}).
		Sync(ctx)
	if err != nil {
		return nil, err
	}

	return ctr.Directory("/src").Filter(core.DirectoryFilterOpts{
		Include: []string{"mlflow-state/", "artifacts/"},
	}), nil
}

// Release runs train -> export -> publish -> deploy in one engine session.
// Pass deploy=false to stop after publishing.
func (m *Pipeline) Release(
	ctx context.Context,
	owner string,
	tag string,
	token *dagger.Secret,
	clientId *dagger.Secret,
	clientSecret *dagger.Secret,
	tenantId *dagger.Secret,
	subscriptionId *dagger.Secret,
	// +default=true
	deploy bool,
	// +default="mcr.microsoft.com/azure-cli:latest"
	azureCliImage string,
	// +default="norwayeast"
	location string,
) (ReleaseResult, error) {
	trained, err := m.Train(ctx)
	if err != nil {
		return ReleaseResult{}, err
	}
	exported, err := m.Export(ctx, trained)
	if err != nil {
		return ReleaseResult{}, err
	}
	ref, err := m.Publish(ctx, exported, owner, tag, token, "")
	if err != nil || !deploy {
		return ReleaseResult{ModelDirectory: exported, ImageRef: ref, DeployedUrl: ""}, err
	}
	deployOut, err := m.Deploy(ctx, owner, tag, clientId, clientSecret, tenantId, subscriptionId,
		azureCliImage, location)
	if err != nil {
		return ReleaseResult{ModelDirectory: exported, ImageRef: ref, DeployedUrl: ""}, err
	}

	var deployInfo struct {
		URL string `json:"url"`
	}
	if err := json.Unmarshal([]byte(deployOut), &deployInfo); err != nil {
		return ReleaseResult{ModelDirectory: exported, ImageRef: ref, DeployedUrl: ""}, fmt.Errorf("parse deploy output JSON: %w (output: %q)", err, deployOut)
	}

	if _, err := m.SmokeTest(ctx, deployInfo.URL, tag); err != nil {
		return ReleaseResult{ModelDirectory: exported, ImageRef: ref, DeployedUrl: deployInfo.URL}, err
	}

	return ReleaseResult{ModelDirectory: exported, ImageRef: ref, DeployedUrl: deployInfo.URL}, nil
}
