// Package promotion compares the trained model with the deployed (Production) model,
// promotes it if it is better, validates the exported model, and decides whether to
// deploy (notebook 02).
package promotion

import (
	"context"
	"encoding/json"
	"fmt"

	"dagger/vial-pipeline/config"
	"dagger/vial-pipeline/internal/dagger"
	"dagger/vial-pipeline/training"
)

var dag = dagger.Connect()

// The decision written by compare_models.py
type Decision struct {
	Promoted bool   `json:"promoted"`
	Before   string `json:"production_version_before"`
	After    string `json:"production_version_after"`
}

// The container that runs the registry step. There is no separate deployment
// Dockerfile: the training image has every dependency the registry needs.
func Image(source *dagger.Directory) *dagger.Container {
	return training.Image(source)
}

// Compare the trained model with Production, promote it if it is better, export the
// Production model and validate it. Takes the output of training.Train and returns
// models/model, artifacts/, mlflow-state/, validation/, the test images and decision.json.
func Compare(source, trained *dagger.Directory) *dagger.Directory {
	w := config.Workdir
	validate := []string{
		"python", config.ChecksDir + "/scripts/validate_model.py",
		"--model-dir", w + "/models/model",
		"--images-dir", w + "/" + config.TestImagesDir,
		"--expected", config.ChecksDir + "/expected_predictions.csv",
		"--output-dir", w + "/validation",
	}

	ctr := Image(source).
		WithDirectory(w+"/artifacts", trained.Directory("artifacts")).
		WithDirectory(w+"/mlflow-state", trained.Directory("mlflow-state")).
		WithDirectory(w+"/"+config.TestImagesDir, trained.Directory(config.TestImagesDir)).
		WithDirectory(config.ChecksDir+"/scripts", source.Directory("scripts")).
		WithFile(config.ChecksDir+"/expected_predictions.csv", source.File("tests/fixtures/expected_predictions.csv")).
		// Registry step of notebook 02, recording whether the model was promoted
		WithExec([]string{"python", config.ChecksDir + "/scripts/compare_models.py", "--decision", w + "/decision.json"}).
		// Validation never aborts here: its result lands in validation/ and
		// CheckValidation decides, so the outputs can still be exported and reported. It
		// runs from a scratch directory because the serving wrapper writes its inference
		// log relative to the working directory, which must not end up in artifacts/.
		WithDirectory(w+"/validation", dag.Directory()).
		WithDirectory("/tmp/validate", dag.Directory()).
		WithWorkdir("/tmp/validate").
		WithExec(validate, dagger.ContainerWithExecOpts{
			Expect:         dagger.ReturnTypeAny,
			RedirectStdout: w + "/validation/validation.log",
			RedirectStderr: w + "/validation/validation.err",
		}).
		WithWorkdir(w)

	return dag.Directory().
		WithDirectory("models/model", ctr.Directory(w+"/models/model")).
		WithDirectory("artifacts", ctr.Directory(w+"/artifacts")).
		WithDirectory("mlflow-state", ctr.Directory(w+"/mlflow-state")).
		WithDirectory("validation", ctr.Directory(w+"/validation")).
		WithDirectory(config.TestImagesDir, ctr.Directory(w+"/"+config.TestImagesDir)).
		WithFile("decision.json", ctr.File(w+"/decision.json"))
}

// Fail unless validation ran and the model reproduced the expected predictions
func CheckValidation(ctx context.Context, compared *dagger.Directory) error {
	stdout, _ := compared.File("validation/validation.log").Contents(ctx)
	stderr, _ := compared.File("validation/validation.err").Contents(ctx)
	log := stdout + stderr
	raw, err := compared.File("validation/result.json").Contents(ctx)
	if err != nil {
		return fmt.Errorf("model validation did not run:\n%s", log)
	}
	var result struct {
		Passed bool `json:"passed"`
	}
	if err := json.Unmarshal([]byte(raw), &result); err != nil {
		return fmt.Errorf("unreadable validation result: %w", err)
	}
	if !result.Passed {
		return fmt.Errorf("model validation failed:\n%s", log)
	}
	return nil
}

// The decision in the output of Compare
func ReadDecision(ctx context.Context, compared *dagger.Directory) (Decision, error) {
	raw, err := compared.File("decision.json").Contents(ctx)
	if err != nil {
		return Decision{}, err
	}
	var d Decision
	if err := json.Unmarshal([]byte(raw), &d); err != nil {
		return Decision{}, fmt.Errorf("unreadable decision.json: %w", err)
	}
	return d, nil
}

// Whether to deploy: when the model was promoted, or when a deploy is forced (e.g. a
// hotfix to the serving code). Also returns why, for the log.
func ShouldDeploy(d Decision, forceDeploy bool) (bool, string) {
	switch {
	case d.Promoted && d.Before == "":
		return true, fmt.Sprintf("No model in production yet: version %s becomes Production.", d.After)
	case d.Promoted:
		return true, fmt.Sprintf("New model is better: version %s replaces version %s as Production.", d.After, d.Before)
	case forceDeploy:
		return true, fmt.Sprintf("Production model (version %s) is kept, but a deploy was forced.", d.After)
	default:
		return false, fmt.Sprintf("Production model (version %s) is at least as good: nothing to deploy.", d.After)
	}
}
