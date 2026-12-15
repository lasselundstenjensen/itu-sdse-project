package main

import (
	"context"
	"fmt"
	"os"

	"dagger.io/dagger"
)

func main() {
	ctx := context.Background()

	client, err := dagger.Connect(ctx, dagger.WithLogOutput(os.Stderr))
	if err != nil {
		fmt.Fprintln(os.Stderr, "could not connect to Dagger:", err)
		os.Exit(1)
	}
	defer client.Close()

	// Exclude local data and build folders but keep the DVC cache.
	src := client.Host().Directory("..", dagger.HostDirectoryOpts{
		Exclude: []string{
			"dagger", "artifacts", "models", ".venv", "**/__pycache__",
			"data/images/metadata.csv", "data/images/raw",
			"data/test/metadata.csv",
		},
	})

	python := client.Container().
		From("python:3.13-slim").
		WithEnvVariable("PYTHONPATH", "src").
		WithEnvVariable("DVC_NO_ANALYTICS", "1").
		WithDirectory("/app", src).
		WithWorkdir("/app").
		WithExec([]string{"pip", "install", "--no-cache-dir", "torch==2.15.0+cpu", "torchvision==0.29.2+cpu", "--index-url", "https://download.pytorch.org/whl/cpu"}).
		WithExec([]string{"pip", "install", "--no-cache-dir", "-r", "notebooks/requirements.txt"})

	// Step 1: restore metadata and download images
	data := python.
		WithExec([]string{"dvc", "checkout"}).
		WithExec([]string{"sh", "-c", "python -c 'from ccds.dataset import pull_data_from_dvc; pull_data_from_dvc()' && ls data/images/raw | wc -l"})

	out, err := data.Stdout(ctx)
	if err != nil {
		fmt.Fprintln(os.Stderr, "step failed: get data", err)
		os.Exit(1)
	}
	fmt.Print(out)

	// Steps 2 and 3: prepare data and train model
	trained := data.
		WithExec([]string{"python", "-m", "ccds.modeling.train"})

	out, err = trained.Stdout(ctx)
	if err != nil {
		fmt.Fprintln(os.Stderr, "step failed: train model", err)
		os.Exit(1)
	}
	fmt.Print(out)

	// Step 4: export the trained model checkpoint
	if err := os.MkdirAll("../artifacts", 0755); err != nil {
		fmt.Fprintln(os.Stderr, "could not create artifacts folder:", err)
		os.Exit(1)
	}

	_, err = trained.File("/app/artifacts/vial_cnn_model.pth").
		Export(ctx, "../artifacts/vial_cnn_model.pth")
	if err != nil {
		fmt.Fprintln(os.Stderr, "step failed: save model", err)
		os.Exit(1)
	}

	fmt.Println("Model exported to artifacts/vial_cnn_model.pth")

	// Step 5: export the wrapped model for the validator
	exported := trained.
		WithExec([]string{"python", "-m", "ccds.modeling.export"})

	out, err = exported.Stdout(ctx)
	if err != nil {
		fmt.Fprintln(os.Stderr, "step failed: export model", err)
		os.Exit(1)
	}
	fmt.Print(out)

	_, err = exported.File("/app/artifacts/model.pkl").
		Export(ctx, "../artifacts/model.pkl")
	if err != nil {
		fmt.Fprintln(os.Stderr, "step failed: save exported model", err)
		os.Exit(1)
	}

	fmt.Println("Model exported to artifacts/model.pkl")

	// Step 6: export deployment artifacts
	_, err = exported.Directory("/app/models/model").
		Export(ctx, "../models/model")
	if err != nil {
		fmt.Fprintln(os.Stderr, "step failed: save MLflow model", err)
		os.Exit(1)
	}

	_, err = exported.File("/app/artifacts/version.json").
		Export(ctx, "../artifacts/version.json")
	if err != nil {
		fmt.Fprintln(os.Stderr, "step failed: save version information", err)
		os.Exit(1)
	}

	_, err = trained.File("/app/artifacts/drift_baseline_stats.json").
		Export(ctx, "../artifacts/drift_baseline_stats.json")
	if err != nil {
		fmt.Fprintln(os.Stderr, "step failed: save drift baseline", err)
		os.Exit(1)
	}

	fmt.Println("Deployment artifacts exported successfully")
}
