// Template

package main

import (
	"context"
	"fmt"
	"os"
	"strings"

	"dagger.io/dagger"
)

func main() {
	ctx := context.Background()

	if err := Pipeline(ctx); err != nil {
		fmt.Println("Error:", err)
		panic(err)
	}
}

func Pipeline(ctx context.Context) error {
	client, err := dagger.Connect(ctx)
	if err != nil {
		return err
	}
	defer client.Close()

	// Only copy what the pipeline needs into the container.
	// data/ and models/ are not on the list, so the container
	// always starts from a fresh machine - the pipeline must
	// build everything itself.
	project := client.Host().Directory(".", dagger.HostDirectoryOpts{
		Include: []string{
			"source_code",
			"pyproject.toml",
			"uv.lock",
			".dvc",
			".dvcignore",
			"data/images/metadata.csv.dvc",
			"data/test/metadata.csv.dvc",
		},
	})

	// Base container: uv image with your Python version,
	// with dependencies installed from the lockfile
	python := client.Container().
		From("ghcr.io/astral-sh/uv:python3.13-bookworm").
		WithDirectory("/app", project).
		WithWorkdir("/app").
		WithExec([]string{"uv", "sync"}).
		WithNewFile("/app/.dvc/config.local", "[core]\n    no_scm = true\n")

	// Stage 1: Data
	data := python.WithExec([]string{"uv", "run", "python", "-m", "source_code.dataset"})
	if _, err := data.Directory("data").Export(ctx, "data"); err != nil {
		return err
	}
	if _, err := data.Directory("mlflow-state").Export(ctx, "mlflow-state"); err != nil {
		return err
	}

	// Stage 2: Train
	train := data.WithExec([]string{"uv", "run", "python", "-m", "source_code.modeling.train"})
	if _, err := train.Directory("artifacts").Export(ctx, "artifacts"); err != nil {
		return err
	}
	if _, err := train.Directory("mlflow-state").Export(ctx, "mlflow-state"); err != nil {
		return err
	}

	// Stage 3: Model Selection
	selection := train.WithExec([]string{"uv", "run", "python", "-m", "source_code.modeling.model_selection"})
	if _, err := selection.Directory("models").Export(ctx, "models"); err != nil {
		return err
	}

	// Stage 4: Deploy
	deploy := selection.
		WithExposedPort(5001).
		WithEntrypoint([]string{"uv", "run", "--no-sync", "uvicorn", "source_code.modeling.deploy:app", "--host", "0.0.0.0", "--port", "5001"})

	if os.Getenv("GITHUB_EVENT_NAME") == "push" {
		secret := client.SetSecret("ghcr-token", os.Getenv("GITHUB_TOKEN"))
		owner := strings.ToLower(os.Getenv("GITHUB_REPOSITORY_OWNER"))
		ref := fmt.Sprintf("ghcr.io/%s/model-serve:%s", owner, os.Getenv("GITHUB_SHA"))

		addr, err := deploy.
			WithRegistryAuth("ghcr.io", os.Getenv("GITHUB_ACTOR"), secret).
			Publish(ctx, ref)
		if err != nil {
			return err
		}
		fmt.Println("published", addr)
	} else {
		// if not a push on main: no deploy, just check it runs
		// TALK ABOUT THIS, DO WE WANT IT ?
		if _, err := deploy.Sync(ctx); err != nil {
			return err
		}
	}

	return nil

}
