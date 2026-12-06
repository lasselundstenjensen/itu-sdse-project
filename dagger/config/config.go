// Package config holds the settings the pipeline's subdomains share: base images,
// paths in the repository and inside containers, and the serving port.
package config

const (
	PythonImage = "python:3.13.3-slim"
	UVImage     = "ghcr.io/astral-sh/uv:0.9.8"
	GoImage     = "golang:1.27.3-alpine" // keep in sync with the go directive in dagger/go.mod
	AlpineImage = "alpine:3.22"

	// Working directory of the project inside the containers
	Workdir         = "/app"
	TrainDockerfile = "vial_classifier/modeling/Dockerfile"
	ServeDockerfile = "vial_classifier/serving/Dockerfile"
	// Port the serving app listens on
	ServingPort = 5001
	// Held-out test images (with metadata.csv), relative to the repository root
	TestImagesDir = "data/raw/images/test"
	// Where the pipeline's own scripts and fixtures are put inside containers
	ChecksDir = "/opt/checks"
)
