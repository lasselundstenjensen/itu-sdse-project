// Package training builds the training image, downloads the data and trains the model
// (notebook 01).
package training

import (
	"context"
	"fmt"
	"strconv"

	"dagger/vial-pipeline/config"
	"dagger/vial-pipeline/internal/dagger"
)

var dag = dagger.Connect()

// How often to run the image download before giving up
const downloadAttempts = 3

// The training image, built from vial_classifier/modeling/Dockerfile
func Image(source *dagger.Directory) *dagger.Container {
	return source.
		DockerBuild(dagger.DirectoryDockerBuildOpts{Dockerfile: config.TrainDockerfile}).
		WithWorkdir(config.Workdir)
}

// Download the data and train the model. state is the MLflow state (mlflow-state/) of
// the previous main run, or nil for an empty registry; epochs and limit > 0 shorten
// the run. Returns artifacts/, mlflow-state/ and the held-out test images.
func Train(
	ctx context.Context, source, state *dagger.Directory, epochs, limit int,
) (*dagger.Directory, error) {
	trainCmd := []string{"python", "-m", "vial_classifier.modeling.train"}
	if epochs > 0 {
		trainCmd = append(trainCmd, "--epochs", strconv.Itoa(epochs))
	}
	if limit > 0 {
		trainCmd = append(trainCmd, "--limit", strconv.Itoa(limit))
	}

	ctr := Image(source)
	if state != nil {
		// Always the same absolute path: MLflow stores absolute artifact locations
		ctr = ctr.WithDirectory(config.Workdir+"/mlflow-state", state)
	}
	ctr, err := downloadData(ctx, ctr)
	if err != nil {
		return nil, err
	}
	ctr = ctr.WithExec(trainCmd)

	return dag.Directory().
		WithDirectory("artifacts", ctr.Directory(config.Workdir+"/artifacts")).
		WithDirectory("mlflow-state", ctr.Directory(config.Workdir+"/mlflow-state")).
		WithDirectory(config.TestImagesDir, ctr.Directory(config.Workdir+"/"+config.TestImagesDir)), nil
}

// Run the data download (vial_classifier.dataset) until it succeeds. The object store
// occasionally times out on single files; the download skips files it already has, so
// a retry only fetches what is still missing.
func downloadData(ctx context.Context, ctr *dagger.Container) (*dagger.Container, error) {
	download := []string{"python", "-m", "vial_classifier.dataset"}
	for attempt := 1; attempt <= downloadAttempts; attempt++ {
		ctr = ctr.
			WithEnvVariable("DOWNLOAD_ATTEMPT", strconv.Itoa(attempt)).
			WithExec(download, dagger.ContainerWithExecOpts{Expect: dagger.ReturnTypeAny})
		code, err := ctr.ExitCode(ctx)
		if err != nil {
			return nil, err
		}
		if code == 0 {
			return ctr, nil
		}
		fmt.Printf("Image download incomplete (attempt %d/%d)\n", attempt, downloadAttempts)
	}
	return nil, fmt.Errorf("image download failed after %d attempts", downloadAttempts)
}
