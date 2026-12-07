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

	python := baseContainer(client)

	// Stage 1: Data
	data := dataStage(python)
	if _, err := data.Directory("data").Export(ctx, "data"); err != nil {
		return err
	}

	// Stage 2: Train
	train := trainStage(data)
	if _, err := train.Directory("artifacts").Export(ctx, "artifacts"); err != nil {
		return err
	}

	// Stage 3: Model Selection
	selection := selectionStage(train)
	if _, err := selection.Directory("models").Export(ctx, "models"); err != nil {
		return err
	}

	// Stage 4: Deploy
	deploy := deployStage(selection)

	if shouldPublish(
		os.Getenv("GITHUB_EVENT_NAME"),
		os.Getenv("GITHUB_REF"), //should be main
	) {
		secret := client.SetSecret("ghcr-token", os.Getenv("GITHUB_TOKEN"))
		//owner := strings.ToLower(os.Getenv("GITHUB_REPOSITORY_OWNER"))
		//ref := fmt.Sprintf("ghcr.io/%s/model-serve:%s", owner, os.Getenv("GITHUB_SHA"))
		ref, err := imageReference(
			os.Getenv("GITHUB_REPOSITORY_OWNER"),
			os.Getenv("GITHUB_SHA"),
		)
		if err != nil {
			return err
		}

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

func baseContainer(client *dagger.Client) *dagger.Container {
	// Only copy what the pipeline needs into the container.
	// data/ and models/ are not on the list, so the container
	// always starts from a fresh machine - the pipeline must
	// build everything itself.
	project := client.Host().Directory(".", dagger.HostDirectoryOpts{
		Include: []string{
			".git",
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
		WithExec([]string{"uv", "sync"})

	return python
}

func dataStage(python *dagger.Container) *dagger.Container {
	return python.WithExec([]string{"uv", "run", "python", "-m", "source_code.dataset"})
}

func trainStage(data *dagger.Container) *dagger.Container {
	return data.WithExec([]string{"uv", "run", "python", "-m", "source_code.modeling.train"})
}

func selectionStage(train *dagger.Container) *dagger.Container {
	return train.WithExec([]string{"uv", "run", "python", "-m", "source_code.modeling.model_selection"})
}

func deployStage(selection *dagger.Container) *dagger.Container {
	return selection.
		WithExposedPort(5001).
		WithEntrypoint([]string{"uv", "run", "--no-sync", "python", "-m", "source_code.modeling.deploy"})
}

// functions created to be able to do testing:

func imageReference(owner, sha string) (string, error) {
	if owner =="" || sha==""{
		return "", fmt.Errorf("Owner and sha must be set (owner=%q, sha=%q)", owner, sha)
	}
		 
	return fmt.Sprintf(
		"ghcr.io/%s/model-serve:%s",
		strings.ToLower(owner),
		sha), nil
}

func shouldPublish(event, ref string) bool {
	return event == "push" && ref == "refs/heads/main"
}