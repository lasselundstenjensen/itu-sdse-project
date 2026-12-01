package main

import (
	"context"
	"fmt"

	"dagger.io/dagger"
)

func main() {
	// Create a shared context
	ctx := context.Background()

	// Run the stages of the pipeline
	if err := Build(ctx); err != nil {
		fmt.Println("Error:", err)
		panic(err)
	}
}

// Build runs the training pipeline in a container and copies the results back to the host.
func Build(ctx context.Context) error {
	// Initialize Dagger client
	client, err := dagger.Connect(ctx)
	if err != nil {
		return err
	}
	defer client.Close()

	// The repository root (one level up from go/), without local outputs and caches,
	// so every run starts from the committed code and data only
	source := client.Host().Directory("..", dagger.HostDirectoryOpts{
		Exclude: []string{
			".venv",
			"go",
			"notebooks",
			"mlflow-state",
			"artifacts",
			"models/model",
			"data/images/raw",
			"data/test/*.jpg",
			"**/__pycache__",
			".pytest_cache",
		},
	})

	python := client.Container().From("python:3.13-bookworm").
		WithMountedCache("/root/.cache/pip", client.CacheVolume("pip-cache")).
		WithDirectory("/app", source).
		WithWorkdir("/app").
		WithExec([]string{"python", "--version"})

	python = python.
		WithExec([]string{
			"pip", "install", "torch==2.13.0", "torchvision==0.28.0",
			"--index-url", "https://download.pytorch.org/whl/cpu",
		}).
		WithExec([]string{"pip", "install", "-e", ".[dev]"})

	_, err = python.Sync(ctx)
	return err
}
