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

// DeployToAzure updates the existing Container App to the just-published image.
// Azure service principal credentials are mounted as a Dagger secret.
func (m *ItuMlopsProject) DeployToAzure(
	ctx context.Context,
	imageReference string,
	azureCredentials *dagger.Secret,
) (string, error) {
	const deployScript = `python - "$IMAGE_REFERENCE" <<'PY'
import json
import subprocess
import sys
import time

resource_group = "mlops-itu-rg"
app_name = "mlops-itu-jtk"
image = sys.argv[1]

def az(*args):
    result = subprocess.run(["az", *args], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip()

revision = az(
    "containerapp", "update", "--name", app_name,
    "--resource-group", resource_group, "--image", image,
    "--query", "properties.latestRevisionName", "--output", "tsv",
)
if not revision:
    raise RuntimeError("Azure did not return the name of the updated revision")

deadline = time.monotonic() + 600
last_state = "unknown"
while time.monotonic() < deadline:
    details = json.loads(az(
        "containerapp", "revision", "show", "--name", app_name,
        "--resource-group", resource_group, "--revision", revision,
        "--output", "json",
    ))
    properties = details.get("properties", {})
    containers = properties.get("template", {}).get("containers", [])
    deployed_image = containers[0].get("image") if containers else None
    if deployed_image != image:
        raise RuntimeError(
            f"Revision {revision} uses image {deployed_image!r}; expected {image!r}"
        )
    running = properties.get("runningState", "Unknown")
    health = properties.get("healthState", "Unknown")
    provision = properties.get("provisioningState", "Unknown")
    last_state = f"runningState={running}, healthState={health}, provisioningState={provision}"
    if running == "Running" and health == "Healthy":
        print(json.dumps({"image": image, "revision": revision, "status": "Healthy"}))
        break
    if running in ("Failed", "Stopped", "Degraded") or health == "Unhealthy" or provision == "Failed":
        raise RuntimeError(f"Revision {revision} failed: {last_state}")
    time.sleep(10)
else:
    raise RuntimeError(f"Timed out waiting for revision {revision} to become healthy: {last_state}")
PY`

	return dag.Container().
		From("mcr.microsoft.com/azure-cli:latest").
		WithSecretVariable("AZURE_CREDENTIALS", azureCredentials).
		WithEnvVariable("IMAGE_REFERENCE", imageReference).
		WithExec([]string{
			"sh", "-c",
			`eval "$(python -c 'import json,os,shlex; c=json.loads(os.environ["AZURE_CREDENTIALS"]); fields={"AZURE_CLIENT_ID":"clientId","AZURE_CLIENT_SECRET":"clientSecret","AZURE_TENANT_ID":"tenantId","AZURE_SUBSCRIPTION_ID":"subscriptionId"}; assert all(isinstance(c.get(k),str) and c[k] for k in fields.values()), "Azure credentials JSON is missing required fields"; print(" ".join("export "+name+"="+shlex.quote(c[key]) for name,key in fields.items()))')" && az login --service-principal --username "$AZURE_CLIENT_ID" --password "$AZURE_CLIENT_SECRET" --tenant "$AZURE_TENANT_ID" --output none && az extension add --name containerapp --upgrade --yes && az account set --subscription "$AZURE_SUBSCRIPTION_ID" && ` + deployScript,
		}).
		Stdout(ctx)
}
