// Package serving builds the serving image: vial_classifier/serving/Dockerfile with the
// exported model and its drift baseline added at the paths the serving app reads.
package serving

import (
	"dagger/vial-pipeline/config"
	"dagger/vial-pipeline/internal/dagger"
)

// The serving image for a model (models/model) and its drift baseline, built for
// platform (Azure Container Apps runs linux/amd64)
func Image(
	source, model *dagger.Directory, baseline *dagger.File, platform dagger.Platform,
) *dagger.Container {
	return source.
		DockerBuild(dagger.DirectoryDockerBuildOpts{
			Dockerfile: config.ServeDockerfile,
			Platform:   platform,
		}).
		WithDirectory(config.Workdir+"/models/model", model).
		WithFile(config.Workdir+"/artifacts/drift_baseline_stats.json", baseline)
}
