# Go tests of the Dagger pipeline

Unit tests for the pipeline's Go packages. `dagger call go-test` (part of `dagger call check`,
which runs on every pull request) runs `go test ./...` on the module, so every `*_test.go`
file in this folder runs automatically.

`dagger/main.go` is only the Dagger API (`package main`, which Go does not let tests import);
the logic lives in one package per subdomain, and the tests import those:

| Package | What it does | How to test it |
|---|---|---|
| `dagger/vial-pipeline/promotion` | Reads the comparison result, validation gate, `ShouldDeploy` | `ShouldDeploy` with plain `Decision` values |
| `dagger/vial-pipeline/smoke` | HTTP checks of a serving app (`Tester`), test image choice (`PickSample`) | `net/http/httptest` server that plays the app |
| `dagger/vial-pipeline/azure` | GitHub OIDC token, ACR push token, Container App update | `httptest` servers for GitHub/ACR, a fake `azcore.TokenCredential`, plain `armappcontainers.ContainerApp` values |
| `checks`, `training`, `serving`, `hosting`, `pipeline` | Containers and calls to Dagger and Azure | Mostly covered by running the pipeline; tests can run containers, since `go-test` gives them a Dagger session |

Name files after the package they test (`smoke_test.go`, `azure_test.go`, ...) and use
`package tests`.

Run them through Dagger (the Dagger CLI is in the project's `.venv`); the packages connect to
the Dagger engine when they load, so a plain `go test` outside Dagger does not work:

```bash
uv run dagger call go-test
```
