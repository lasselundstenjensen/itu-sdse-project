// Package checks runs the unit checks every pull request must pass: ruff, pyright,
// pytest (tests/) and go test (dagger/tests/).
package checks

import (
	"context"
	"fmt"
	"strings"

	"dagger/vial-pipeline/config"
	"dagger/vial-pipeline/internal/dagger"
)

var dag = dagger.Connect()

// Python 3.13 + uv with the locked dependencies (dev tools included) and the project installed
func DevEnv(source *dagger.Directory) *dagger.Container {
	return dag.Container().
		From(config.PythonImage).
		WithFile("/usr/local/bin/uv", dag.Container().From(config.UVImage).File("/uv")).
		WithMountedCache("/root/.cache/uv", dag.CacheVolume("uv-cache")).
		WithEnvVariable("UV_LINK_MODE", "copy").
		WithEnvVariable("UV_PYTHON_DOWNLOADS", "never").
		WithWorkdir(config.Workdir).
		// Dependencies first, in their own cached layer: only pyproject/uv.lock invalidate it
		WithFile("pyproject.toml", source.File("pyproject.toml")).
		WithFile("uv.lock", source.File("uv.lock")).
		WithExec([]string{"uv", "sync", "--frozen", "--no-install-project"}).
		WithDirectory(".", source).
		WithExec([]string{"uv", "sync", "--frozen"})
}

// Check formatting and lint rules (ruff)
func Lint(ctx context.Context, source *dagger.Directory) (string, error) {
	return DevEnv(source).
		WithExec([]string{"uv", "run", "--frozen", "ruff", "format", "--check"}).
		WithExec([]string{"uv", "run", "--frozen", "ruff", "check"}).
		Stdout(ctx)
}

// Check types (pyright, configured in pyproject.toml)
func Typecheck(ctx context.Context, source *dagger.Directory) (string, error) {
	return DevEnv(source).
		WithExec([]string{"uv", "run", "--frozen", "pyright"}).
		Stdout(ctx)
}

// Run the fast Python test suite (pytest, no network or data needed)
func PyTest(ctx context.Context, source *dagger.Directory) (string, error) {
	return DevEnv(source).
		WithExec([]string{"uv", "run", "--frozen", "pytest", "-q", "-m", "not slow"}).
		Stdout(ctx)
}

// Run the Go tests of the Dagger module (go test ./..., which includes dagger/tests/).
// module is the module's source including the generated Dagger SDK
// (dag.CurrentModule().Source()), which is git-ignored in the repository.
func GoTest(ctx context.Context, module *dagger.Directory) (string, error) {
	return dag.Container().
		From(config.GoImage).
		WithMountedCache("/go/pkg/mod", dag.CacheVolume("go-mod")).
		WithMountedCache("/root/.cache/go-build", dag.CacheVolume("go-build")).
		WithEnvVariable("CGO_ENABLED", "0").
		WithDirectory("/src", module).
		WithWorkdir("/src").
		// The pipeline's packages connect to the Dagger engine when the test binary
		// starts, so the tests get a session (they can also run containers)
		WithExec([]string{"go", "test", "./..."}, dagger.ContainerWithExecOpts{
			ExperimentalPrivilegedNesting: true,
		}).
		Stdout(ctx)
}

// Run every check, stopping at the first failure. Add new checks to the list.
func All(ctx context.Context, source, module *dagger.Directory) (string, error) {
	checks := []struct {
		name string
		run  func(context.Context) (string, error)
	}{
		{"lint (ruff)", func(ctx context.Context) (string, error) { return Lint(ctx, source) }},
		{"type check (pyright)", func(ctx context.Context) (string, error) { return Typecheck(ctx, source) }},
		{"python tests (pytest, tests/)", func(ctx context.Context) (string, error) { return PyTest(ctx, source) }},
		{"go tests (go test, dagger/tests/)", func(ctx context.Context) (string, error) { return GoTest(ctx, module) }},
	}
	var report strings.Builder
	for _, check := range checks {
		out, err := check.run(ctx)
		if err != nil {
			return "", fmt.Errorf("%s failed: %w", check.name, err)
		}
		fmt.Fprintf(&report, "== %s\n%s\n", check.name, strings.TrimSpace(out))
	}
	return report.String(), nil
}
