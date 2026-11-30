// Package pipeline runs the whole CI/CD chain: check, train, compare with the deployed
// model, validate, and publish and deploy the model if it should be deployed.
package pipeline

import (
	"context"
	"encoding/json"
	"fmt"

	"dagger/vial-pipeline/checks"
	"dagger/vial-pipeline/config"
	"dagger/vial-pipeline/hosting"
	"dagger/vial-pipeline/internal/dagger"
	"dagger/vial-pipeline/promotion"
	"dagger/vial-pipeline/training"
)

type Options struct {
	// The repository
	Source *dagger.Directory
	// The Dagger module's source with its generated SDK, for the Go tests
	Module *dagger.Directory
	// MLflow state of the previous main run, or nil for an empty registry
	State *dagger.Directory
	// Shorten training (quick runs only); 0 means the configured default
	Epochs, Limit int
	// Deploy even if the model is not better
	ForceDeploy bool
	// Where to deploy; nil means no deployment
	Target *hosting.Target
}

// Run the chain. Returns the outputs of promotion.Compare plus deployment.json when a
// deploy happened.
func Run(ctx context.Context, o Options) (*dagger.Directory, error) {
	if _, err := checks.All(ctx, o.Source, o.Module); err != nil {
		return nil, err
	}
	trained, err := training.Train(ctx, o.Source, o.State, o.Epochs, o.Limit)
	if err != nil {
		return nil, err
	}
	compared := promotion.Compare(o.Source, trained)
	if err := promotion.CheckValidation(ctx, compared); err != nil {
		return nil, err
	}
	decision, err := promotion.ReadDecision(ctx, compared)
	if err != nil {
		return nil, err
	}

	deploy, why := promotion.ShouldDeploy(decision, o.ForceDeploy)
	fmt.Println(why)
	if !deploy {
		return compared, nil
	}
	if o.Target == nil {
		fmt.Println("No deployment target set (with-azure): skipping the deploy.")
		return compared, nil
	}

	// models/model is always the Production model. Training is deterministic, so this
	// run's drift baseline matches it even when a forced deploy keeps an older version.
	testImages := compared.Directory(config.TestImagesDir)
	image, err := hosting.Publish(ctx, *o.Target, o.Source,
		compared.Directory("models/model"), compared.File("artifacts/drift_baseline_stats.json"), testImages)
	if err != nil {
		return nil, err
	}
	url, err := hosting.Deploy(ctx, *o.Target, image, decision.After, testImages)
	if err != nil {
		return nil, err
	}
	fmt.Printf("Deployed %s at %s\n", image, url)

	deployment, err := json.Marshal(map[string]string{"image": image, "url": url})
	if err != nil {
		return nil, err
	}
	return compared.WithNewFile("deployment.json", string(deployment)+"\n"), nil
}
