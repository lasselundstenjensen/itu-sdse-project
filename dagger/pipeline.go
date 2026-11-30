package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"

	"dagger.io/dagger"
)

const (
	pythonImage = "python:3.13-slim"
	appDir      = "/usr/local/app"
	dockerfile  = "docker/Dockerfile.dockerfile"
)

func main() {
	ctx := context.Background()

	if err := Build(ctx); err != nil {
		fmt.Fprintf(os.Stderr, "Pipeline failed: %v\n", err)
		os.Exit(1)
	}

	fmt.Println("Pipeline completed successfully.")
}

// Build runs Go tests on every invocation.
// Training, output validation, Docker build and integration tests
// only run when APP_ENV=production.
func Build(ctx context.Context) error {
	// 1. Run Go unit tests.
	if err := runGoTests(); err != nil {
		return fmt.Errorf("Go tests: %w", err)
	}

	fmt.Println("Go tests passed.")

	// 2. Connect to Dagger.
	client, err := dagger.Connect(ctx)
	if err != nil {
		return fmt.Errorf("connect to Dagger: %w", err)
	}
	defer client.Close()

	// Pipeline must be run from dagger/.
	source := client.Host().Directory("..")

	// 3. Prepare Python environment using existing project files.
	python := client.Container().
		From(pythonImage).
		WithExec([]string{
			"sh", "-c",
			"apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates git && rm -rf /var/lib/apt/lists/*",
		}).
		WithDirectory(appDir, source).
		WithWorkdir(appDir).
		WithEnvVariable("APP_ENV", getAppEnvironment()).
		WithEnvVariable("PYTHONDONTWRITEBYTECODE", "1").
		WithEnvVariable("PYTHONUNBUFFERED", "1").
		WithExec([]string{
			"python", "-m", "pip", "install",
			"--no-cache-dir", "-r", "requirements.txt",
		})

	// 4. Skip training and integration tests outside production mode.
	if getAppEnvironment() != "production" {
		if _, err := python.Sync(ctx); err != nil {
			return fmt.Errorf("Python environment setup: %w", err)
		}

		fmt.Println("Development mode: Go tests and Python dependencies checked; training and integration tests skipped.")
		return nil
	}

	// 5. Train the model.
	trained := python.WithExec([]string{
		"python", "-m", "src.main",
	})

	if _, err := trained.Sync(ctx); err != nil {
		return fmt.Errorf("model training: %w", err)
	}

	fmt.Println("Model training completed.")

	// 6. Export generated model and artifacts to repository root.
	if _, err := trained.Directory(filepath.Join(appDir, "models")).
		Export(ctx, "../models"); err != nil {
		return fmt.Errorf("export models: %w", err)
	}

	if _, err := trained.Directory(filepath.Join(appDir, "artifacts")).
		Export(ctx, "../artifacts"); err != nil {
		return fmt.Errorf("export artifacts: %w", err)
	}

	fmt.Println("Model and artifacts exported.")

	// 7. Validate training outputs.
	if err := validateOutputs(".."); err != nil {
		return fmt.Errorf("training output validation: %w", err)
	}

	fmt.Println("Training outputs validated successfully.")

	// 8. Build Docker context using generated model and artifacts.
	buildContext := source.
		WithDirectory(
			"models",
			trained.Directory(filepath.Join(appDir, "models")),
		).
		WithDirectory(
			"artifacts",
			trained.Directory(filepath.Join(appDir, "artifacts")),
		)

	// 9. Build the actual serving Docker image.
	servingImage := buildContext.DockerBuild(
		dagger.DirectoryDockerBuildOpts{
			Dockerfile: dockerfile,
		},
	)

	fmt.Println("Serving Docker image built.")

	// 10. Smoke-test the FastAPI application.
	if _, err := servingImage.
		WithExec([]string{
			"python", "-c",
			"from src.deployment.fastapi import app; print('FastAPI import OK')",
		}).
		Sync(ctx); err != nil {
		return fmt.Errorf("serving image smoke test: %w", err)
	}

	fmt.Println("FastAPI smoke test passed.")

	// 11. Start the serving image as a Dagger service.
	server := servingImage.
		WithExposedPort(8000).
		AsService()

	// 12. Prepare integration test container.
	// Reuse the built image so tests have the same dependencies,
	// source code, model and artifacts as the serving application.
	integrationTests := servingImage.
		WithDirectory(
			filepath.Join(appDir, "tests"),
			source.Directory("tests"),
		).
		WithDirectory(
			filepath.Join(appDir, "data"),
			source.Directory("data"),
		).
		WithDirectory(
			filepath.Join(appDir, "data", "test"),
			testData(client),
		).
		WithWorkdir(appDir).
		WithServiceBinding("server", server).
		WithEnvVariable("API_URL", "http://server:8000").
		// Wait until the scoring server behind FastAPI is ready.
		WithExec([]string{
			"python", "-c", `
import time, urllib.request, sys
for _ in range(60):
    try:
        if urllib.request.urlopen("http://server:8000/health", timeout=2).status == 200:
            sys.exit(0)
    except Exception:
        pass
    time.sleep(1)
print("server never became healthy")
sys.exit(1)
`,
		})

	// Data check

	if _, err := integrationTests.
		WithExec([]string{
			"sh", "-c",
			"ls -lah data/test && test -f data/test/metadata.csv",
		}).
		Sync(ctx); err != nil {
		return fmt.Errorf("test data is missing: %w", err)
	}

	// 13. Run the endpoint test first.
	// This sends an inference request and creates an inference log.
	if _, err := integrationTests.
		WithExec([]string{
			"python", "-m", "pytest", "-v",
			"tests/test_endpoints.py",
		}).
		Sync(ctx); err != nil {
		return fmt.Errorf("API endpoint integration test: %w", err)
	}

	fmt.Println("API endpoint integration test passed.")

	// 14. Run drift test after inference has generated a log.
	if _, err := integrationTests.
		WithExec([]string{
			"python", "-m", "pytest", "-v",
			"tests/test_drift.py",
		}).
		Sync(ctx); err != nil {
		return fmt.Errorf("drift integration test: %w", err)
	}

	fmt.Println("Drift integration test passed.")

	return nil
}

// Runs Go unit tests from the dagger/ directory.
func runGoTests() error {
	cmd := exec.Command("go", "test", "./...")
	cmd.Dir = "."
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	return cmd.Run()
}

// Downloads test data inside a container and returns data/test
func testData(client *dagger.Client) *dagger.Directory {
	const dataVersion = "v1" // bump to force a re-download

	return client.Container().
		From("alpine:3.20").
		WithExec([]string{"apk", "add", "--no-cache", "curl"}).
		WithEnvVariable("DATA_VERSION", dataVersion).
		WithWorkdir("/data/test").
		WithExec([]string{
			"sh", "-c",
			"curl -fsSL -O https://YOUR_HETZNER_HOST/path/metadata.csv && " +
				"curl -fsSL https://YOUR_HETZNER_HOST/path/images.tar.gz | tar xz",
		}).
		Directory("/data/test")
}
