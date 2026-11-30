// CI/CD pipeline for the vial impurity classifier.
//
// This file is only the Dagger API: the functions GitHub Actions and developers call
// (`dagger call check`, `dagger call run`, ...). Each one hands over to the package of
// its subdomain:
//
//	checks     lint, type check, Python and Go tests
//	training   training image, data download, training (notebook 01)
//	promotion  compare with Production, validate, decide whether to deploy (notebook 02)
//	serving    serving image
//	smoke      smoke tests of a serving image or a deployed app
//	hosting    publish to Azure Container Registry, deploy to Azure Container Apps
//	azure      Azure login (GitHub OIDC), registry token, app update
//	pipeline   the whole chain (run)
//	config     settings the packages share
//
// The training and serving images are built from Dockerfiles in docker/ (owned by the
// training and serving parts of the team).
package main

import (
	"context"
	"errors"

	"dagger/vial-pipeline/checks"
	"dagger/vial-pipeline/hosting"
	"dagger/vial-pipeline/internal/dagger"
	"dagger/vial-pipeline/pipeline"
	"dagger/vial-pipeline/promotion"
	"dagger/vial-pipeline/serving"
	"dagger/vial-pipeline/smoke"
	"dagger/vial-pipeline/training"
)

type VialPipeline struct {
	// The repository (without local outputs, virtualenvs and downloaded images)
	Source *dagger.Directory
	// Where to publish and deploy (set with with-azure; none means no deployment)
	Azure *AzureTarget
}

func New(
	// Repository root
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "**/.pytest_cache", ".ruff_cache", ".dvc/tmp", "artifacts", "mlflow-state", "models/model", "models/*.json", "validation", "data/raw/images/**/*.jpg", "data/raw/images/**/metadata.csv", "reference", "docs/superpowers", "dagger", "dagger.json"]
	source *dagger.Directory,
) *VialPipeline {
	return &VialPipeline{Source: source}
}

// ---------------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------------

// Python 3.13 + uv with the locked dependencies (dev tools included) and the project installed
func (m *VialPipeline) DevEnv() *dagger.Container {
	return checks.DevEnv(m.Source)
}

// Check formatting and lint rules (ruff)
func (m *VialPipeline) Lint(ctx context.Context) (string, error) {
	return checks.Lint(ctx, m.Source)
}

// Check types (pyright, configured in pyproject.toml)
func (m *VialPipeline) Typecheck(ctx context.Context) (string, error) {
	return checks.Typecheck(ctx, m.Source)
}

// Run the fast Python test suite (pytest, tests/; no network or data needed)
func (m *VialPipeline) Test(ctx context.Context) (string, error) {
	return checks.PyTest(ctx, m.Source)
}

// Run the Go tests of the pipeline (go test, dagger/tests/)
func (m *VialPipeline) GoTest(ctx context.Context) (string, error) {
	return checks.GoTest(ctx, dag.CurrentModule().Source())
}

// Run every unit check: what pull requests must pass
func (m *VialPipeline) Check(ctx context.Context) (string, error) {
	return checks.All(ctx, m.Source, dag.CurrentModule().Source())
}

// ---------------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------------

// The training image, built from docker/Dockerfile.train
func (m *VialPipeline) TrainImage() *dagger.Container {
	return training.Image(m.Source)
}

// Download the data and train the model (notebook 01). Returns artifacts/, mlflow-state/
// and the held-out test images (data/raw/images/test) for the next steps.
func (m *VialPipeline) Train(
	ctx context.Context,
	// MLflow state (the mlflow-state/ directory) of the previous main run.
	// Omit it to start with an empty registry.
	// +optional
	state *dagger.Directory,
	// Train for this many epochs instead of the configured default (quick runs only)
	// +optional
	epochs int,
	// Use only this many training images, at least 14 (quick runs only)
	// +optional
	limit int,
) (*dagger.Directory, error) {
	return training.Train(ctx, m.Source, state, epochs, limit)
}

// ---------------------------------------------------------------------------------
// Promotion: compare with the deployed model
// ---------------------------------------------------------------------------------

// The container that runs the deployment logic (notebook 02): the training image
func (m *VialPipeline) DeployImage() *dagger.Container {
	return promotion.Image(m.Source)
}

// Compare the trained model with the Production (deployed) model, promote it if it is
// better, export the Production model and validate it (notebook 02). Takes the output
// of Train and returns models/model, artifacts/, mlflow-state/, validation/, the test
// images and decision.json ({"promoted": true|false, ...}).
func (m *VialPipeline) Compare(
	// Output directory of Train
	trained *dagger.Directory,
) *dagger.Directory {
	return promotion.Compare(m.Source, trained)
}

// ---------------------------------------------------------------------------------
// Serving and smoke tests
// ---------------------------------------------------------------------------------

// The serving image: built from docker/Dockerfile.model-serve, with the exported model
// and its drift baseline added at the paths the serving app reads
func (m *VialPipeline) ServeImage(
	// Exported MLflow pyfunc model (models/model)
	model *dagger.Directory,
	// Drift baseline of that model (drift_baseline_stats.json)
	baseline *dagger.File,
	// Target platform (Azure Container Apps runs linux/amd64)
	// +default="linux/amd64"
	platform dagger.Platform,
) *dagger.Container {
	return serving.Image(m.Source, model, baseline, platform)
}

// Start a serving image as a service and check its endpoints
// +cache="never"
func (m *VialPipeline) SmokeTest(
	ctx context.Context,
	// Serving image to test
	image *dagger.Container,
	// Test images (data/raw/images/test, with its metadata.csv); the first one is sent
	testImages *dagger.Directory,
) (string, error) {
	return smoke.TestImage(ctx, image, testImages)
}

// Wait until a deployed app serves the given model version, then check its endpoints
// +cache="never"
func (m *VialPipeline) VerifyDeployment(
	ctx context.Context,
	// Base URL of the app, e.g. https://bkk-zrt.<environment>.azurecontainerapps.io
	url string,
	// Test images (data/raw/images/test, with its metadata.csv); the first one is sent
	testImages *dagger.Directory,
	// Model version /version must report; while the previous revision still answers,
	// the check waits for the new one
	// +optional
	modelVersion string,
) (string, error) {
	return smoke.TestURL(ctx, url, testImages, modelVersion)
}

// ---------------------------------------------------------------------------------
// Hosting: Azure Container Registry + Azure Container Apps
// ---------------------------------------------------------------------------------

// Where to publish and deploy the serving image
type AzureTarget struct {
	// ACR login server, e.g. bkkzrtacr.azurecr.io
	Registry string
	// Resource group that holds the registry and the Container App
	ResourceGroup string
	// Name of the Container App
	ContainerApp string
	// Image tag, e.g. sha-<commit>
	Tag string
	// The managed identity the pipeline logs in as
	TenantID       string
	SubscriptionID string
	ClientID       string
	// GitHub's endpoint for this run's OIDC token, and the bearer token to call it
	OidcRequestURL   *dagger.Secret
	OidcRequestToken *dagger.Secret
}

// Set the Azure deployment target used by Publish, Deploy and Run. Works only inside a
// GitHub Actions job with `id-token: write`, which provides the OIDC token endpoint.
func (m *VialPipeline) WithAzure(
	// ACR login server, e.g. bkkzrtacr.azurecr.io
	registry string,
	// Resource group that holds the registry and the Container App
	resourceGroup string,
	// Name of the Container App
	containerApp string,
	// Microsoft Entra tenant ID
	tenantId string,
	// Azure subscription ID
	subscriptionId string,
	// Client ID of the managed identity the pipeline logs in as
	clientId string,
	// GitHub's OIDC token endpoint: env://ACTIONS_ID_TOKEN_REQUEST_URL
	oidcRequestUrl *dagger.Secret,
	// Bearer token for that endpoint: env://ACTIONS_ID_TOKEN_REQUEST_TOKEN
	oidcRequestToken *dagger.Secret,
	// Image tag, e.g. sha-<commit>
	// +default="latest"
	tag string,
) *VialPipeline {
	m.Azure = &AzureTarget{
		Registry:         registry,
		ResourceGroup:    resourceGroup,
		ContainerApp:     containerApp,
		Tag:              tag,
		TenantID:         tenantId,
		SubscriptionID:   subscriptionId,
		ClientID:         clientId,
		OidcRequestURL:   oidcRequestUrl,
		OidcRequestToken: oidcRequestToken,
	}
	return m
}

// Build the serving image (linux/amd64), smoke-test it and push it to ACR. Returns the
// pushed image as repository@digest (the form Container Apps accepts).
// +cache="never"
func (m *VialPipeline) Publish(
	ctx context.Context,
	// Exported MLflow pyfunc model (models/model)
	model *dagger.Directory,
	// Drift baseline of that model (drift_baseline_stats.json)
	baseline *dagger.File,
	// Test images for the smoke test (data/raw/images/test, with its metadata.csv)
	testImages *dagger.Directory,
) (string, error) {
	target, err := m.target()
	if err != nil {
		return "", err
	}
	return hosting.Publish(ctx, *target, m.Source, model, baseline, testImages)
}

// Point the Container App at the image, then verify the deployment: wait until the app
// serves the new model and smoke-test it. Returns the app's public URL.
// +cache="never"
func (m *VialPipeline) Deploy(
	ctx context.Context,
	// Image reference to deploy (as returned by Publish)
	image string,
	// Model version in the image; the live app must report it on /version
	modelVersion string,
	// Test images for the smoke test (data/raw/images/test, with its metadata.csv)
	testImages *dagger.Directory,
) (string, error) {
	target, err := m.target()
	if err != nil {
		return "", err
	}
	return hosting.Deploy(ctx, *target, image, modelVersion, testImages)
}

// The deployment target for the hosting package (the same fields as AzureTarget, which
// has to live here because it is part of the Dagger API)
func (m *VialPipeline) target() (*hosting.Target, error) {
	if m.Azure == nil {
		return nil, errNoTarget
	}
	t := hosting.Target(*m.Azure)
	return &t, nil
}

var errNoTarget = errors.New("no deployment target: call with-azure first")

// ---------------------------------------------------------------------------------
// The whole pipeline
// ---------------------------------------------------------------------------------

// Check, train, compare with the deployed model, validate, and deploy if the new model
// is better (or if forceDeploy is set) and a target was set with with-azure.
// Returns the outputs of Compare plus deployment.json (export them with
// `export --path out`).
// +cache="never"
func (m *VialPipeline) Run(
	ctx context.Context,
	// MLflow state (the mlflow-state/ directory) of the previous main run.
	// Omit it to start with an empty registry.
	// +optional
	state *dagger.Directory,
	// Train for this many epochs instead of the configured default (quick runs only)
	// +optional
	epochs int,
	// Use only this many training images, at least 14 (quick runs only)
	// +optional
	limit int,
	// Deploy even if the model is not better (e.g. a hotfix to the serving code)
	// +optional
	forceDeploy bool,
) (*dagger.Directory, error) {
	options := pipeline.Options{
		Source:      m.Source,
		Module:      dag.CurrentModule().Source(),
		State:       state,
		Epochs:      epochs,
		Limit:       limit,
		ForceDeploy: forceDeploy,
	}
	if m.Azure != nil {
		options.Target, _ = m.target()
	}
	return pipeline.Run(ctx, options)
}
