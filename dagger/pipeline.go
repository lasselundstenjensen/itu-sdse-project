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

// Build runs Go and Python tests on every invocation.
// Model training, output validation, export and Docker build
// only run when APP_ENV=production.
func Build(ctx context.Context) error {
	// 1. Run Go unit tests for the helper functions.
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

	// 3. Prepare Python environment.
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

	// 4. Run Python tests.
	python = python.WithExec([]string{
		"python", "-m", "pytest", "-v",
	})

	if _, err := python.Sync(ctx); err != nil {
		return fmt.Errorf("Python tests: %w", err)
	}

	fmt.Println("Python tests passed.")

	// 5. Stop here in development mode.
	if getAppEnvironment() != "production" {
		fmt.Println("Development mode: training and Docker build skipped.")
		return nil
	}

	// 6. Train the model.
	trained := python.WithExec([]string{
		"python", "-m", "src.main",
	})

	if _, err := trained.Sync(ctx); err != nil {
		return fmt.Errorf("model training: %w", err)
	}

	fmt.Println("Model training completed.")

	// 7. Export generated model and artifacts to repository root.
	if _, err := trained.Directory(filepath.Join(appDir, "models")).
		Export(ctx, "../models"); err != nil {
		return fmt.Errorf("export models: %w", err)
	}

	if _, err := trained.Directory(filepath.Join(appDir, "artifacts")).
		Export(ctx, "../artifacts"); err != nil {
		return fmt.Errorf("export artifacts: %w", err)
	}

	fmt.Println("Model and artifacts exported.")

	// 8. Validate generated outputs using your helper function.
	if err := validateOutputs(".."); err != nil {
		return fmt.Errorf("training output validation: %w", err)
	}

	fmt.Println("Training outputs validated successfully.")

	// 9. Add generated files to the Docker build context.
	buildContext := source.
		WithDirectory(
			"models",
			trained.Directory(filepath.Join(appDir, "models")),
		).
		WithDirectory(
			"artifacts",
			trained.Directory(filepath.Join(appDir, "artifacts")),
		)

	// 10. Build the serving Docker image.
	servingImage := buildContext.DockerBuild(
		dagger.DirectoryDockerBuildOpts{
			Dockerfile: dockerfile,
		},
	)

	// 11. Smoke-test the FastAPI application.
	if _, err := servingImage.
		WithExec([]string{
			"python", "-c",
			"from src.deployment.fastapi import app; print('FastAPI import OK')",
		}).
		Sync(ctx); err != nil {
		return fmt.Errorf("serving image smoke test: %w", err)
	}

	fmt.Println("Docker image built and FastAPI smoke test passed.")

	return nil
}

// Runs Go unit tests from the dagger directory.
func runGoTests() error {
	cmd := exec.Command("go", "test", "./...")
	cmd.Dir = "."
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	return cmd.Run()
}
