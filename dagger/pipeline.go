package main

import (
	"context"
	"encoding/json"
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
// Training, output validation, artifact export and Docker build
// only run when APP_ENV=production.
func Build(ctx context.Context) error {
	// 1. Run existing Go unit tests.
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

	// The pipeline runs from the dagger directory.
	// The repository root is its parent.
	source := client.Host().Directory("..")

	// 3. Create the Python environment.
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

	// 5. Skip training and image building outside production mode.
	if getAppEnvironment() != "production" {
		fmt.Println("Development mode: training and Docker build skipped.")
		return nil
	}

	// 6. Run model training.
	trained := python.WithExec([]string{
		"python", "-m", "src.main",
	})

	if _, err := trained.Sync(ctx); err != nil {
		return fmt.Errorf("model training: %w", err)
	}

	fmt.Println("Model training completed.")

	// 7. Export generated model and artifacts to the repository root.
	if _, err := trained.Directory(filepath.Join(appDir, "models")).
    Export(ctx, "../models"); err != nil {
    return fmt.Errorf("export models: %w", err)
	}

	if _, err := trained.Directory(filepath.Join(appDir, "artifacts")).
	Export(ctx, "../artifacts"); err != nil {
	return fmt.Errorf("export artifacts: %w", err)
	}

	fmt.Println("Model and artifacts exported.")

	// 8. Validate the actual generated outputs using the same
	// Go function covered by TestValidateOutputs.
	if err := validateOutputs(".."); err != nil {
		return fmt.Errorf("training output validation: %w", err)
	}

	fmt.Println("Training outputs validated successfully.")

	// 9. Include generated files in the Docker build context.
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

	// 11. Smoke-test FastAPI inside the built image.
	if _, err := servingImage.
		WithExec([]string{
			"python", "-c",
			"from src.deployment.fastapi import app; print('FastAPI import OK')",
		}).
		Sync(ctx); err != nil {
		return fmt.Errorf("serving image smoke test: %w", err)
	}

	fmt.Println("Docker image built and FastAPI smoke test passed.")
	fmt.Println("Training, validation and Docker build completed successfully.")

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

// APP_ENV selects the pipeline mode.
// Defaults to development to prevent accidental local training.
func getAppEnvironment() string {
	if mode := os.Getenv("APP_ENV"); mode != "" {
		return mode
	}

	return "development"
}

// Returns true only for an existing regular file.
func checkFileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}

// Returns required files that are missing, not regular files or empty.
func missingOutputs(dir string, required []string) []string {
	var missing []string

	for _, name := range required {
		info, err := os.Stat(filepath.Join(dir, name))

		if err != nil || !info.Mode().IsRegular() || info.Size() == 0 {
			missing = append(missing, name)
		}
	}

	return missing
}

// Checks that a file contains valid, non-empty JSON.
func isValidJSONFile(path string) bool {
	data, err := os.ReadFile(path)

	if err != nil || len(data) == 0 {
		return false
	}

	return json.Valid(data)
}

// Validates the expected trained model and artifact files.
// This function is also tested by TestValidateOutputs.
func validateOutputs(dir string) error {
	required := []string{
		"models/model/MLmodel",
		"artifacts/vial_cnn_model.pth",
		"artifacts/model_results.json",
		"artifacts/drift_baseline_stats.json",
		"artifacts/image_statistics.json",
	}

	if missing := missingOutputs(dir, required); len(missing) > 0 {
		return fmt.Errorf("missing or empty training outputs: %v", missing)
	}

	jsonFiles := []string{
		"artifacts/model_results.json",
		"artifacts/drift_baseline_stats.json",
		"artifacts/image_statistics.json",
	}

	for _, file := range jsonFiles {
		if !isValidJSONFile(filepath.Join(dir, file)) {
			return fmt.Errorf("invalid JSON output: %s", file)
		}
	}

	return nil
}
