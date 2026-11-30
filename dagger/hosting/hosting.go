// Package hosting publishes the serving image to Azure Container Registry (ACR) and
// deploys it to Azure Container Apps.
//
// The Azure resources are created once by hand (see infra/azure/README.md). The
// pipeline has no password for Azure: it authenticates as the managed identity
// bkk-zrt-github with an OIDC token that GitHub issues to the workflow run. Azure
// accepts those tokens only from runs on main (a federated credential on the identity).
package hosting

import (
	"context"
	"fmt"
	"net/http"
	"strings"

	"dagger/vial-pipeline/azure"
	"dagger/vial-pipeline/config"
	"dagger/vial-pipeline/internal/dagger"
	"dagger/vial-pipeline/serving"
	"dagger/vial-pipeline/smoke"

	"github.com/Azure/azure-sdk-for-go/sdk/azcore"
	"github.com/Azure/azure-sdk-for-go/sdk/resourcemanager/appcontainers/armappcontainers/v3"
)

var dag = dagger.Connect()

const (
	serveImageRepo = "model-serve"
	acrTokenUser   = "00000000-0000-0000-0000-000000000000"
)

// Where to publish and deploy, and how to log in
type Target struct {
	// ACR login server, e.g. bkkzrtacr.azurecr.io
	Registry string
	// Resource group that holds the registry and the Container App
	ResourceGroup string
	// Name of the Container App
	ContainerApp string
	// Image tag, e.g. sha-<commit>
	Tag string
	// The managed identity the pipeline logs in as
	TenantID       string
	SubscriptionID string
	ClientID       string
	// GitHub's endpoint for this run's OIDC token, and the bearer token to call it
	OidcRequestURL   *dagger.Secret
	OidcRequestToken *dagger.Secret
}

// Build the serving image (linux/amd64) for a model, smoke-test it and push it to ACR.
// Returns the pushed image as repository@digest (the form Container Apps accepts).
func Publish(
	ctx context.Context, t Target, source, model *dagger.Directory, baseline *dagger.File,
	testImages *dagger.Directory,
) (string, error) {
	image := serving.Image(source, model, baseline, "linux/amd64")
	report, err := smoke.TestImage(ctx, image, testImages)
	if err != nil {
		return "", fmt.Errorf("smoke test failed, image not published: %w", err)
	}
	fmt.Println(report)

	cred, err := credential(t)
	if err != nil {
		return "", fmt.Errorf("create azure credential: %w", err)
	}
	acrToken, err := azure.ACRRefreshToken(ctx, http.DefaultClient, cred, t.TenantID, t.Registry)
	if err != nil {
		return "", fmt.Errorf("exchange ACR token for %s: %w", t.Registry, err)
	}
	acrSecret := dag.SetSecret("acr-refresh-token", acrToken)

	ref := fmt.Sprintf("%s/%s:%s", t.Registry, serveImageRepo, t.Tag)
	pushed, err := image.
		WithRegistryAuth(t.Registry, acrTokenUser, acrSecret).
		Publish(ctx, ref)
	if err != nil {
		return "", fmt.Errorf("push to %s failed: %w", t.Registry, err)
	}
	fmt.Printf("Pushed %s as %s\n", ref, pushed)

	// Deploy by digest only: Container Apps rejects repo:tag@digest (what the push returns)
	// with "Failed to map artifact version to a build request"
	_, digest, ok := strings.Cut(pushed, "@")
	if !ok {
		return "", fmt.Errorf("push of %s returned no digest: %s", ref, pushed)
	}
	return fmt.Sprintf("%s/%s@%s", t.Registry, serveImageRepo, digest), nil
}

// Point the Container App at the image, then verify the deployment: wait until the app
// serves modelVersion and smoke-test it. Returns the app's public URL.
func Deploy(
	ctx context.Context, t Target, image, modelVersion string, testImages *dagger.Directory,
) (string, error) {
	cred, err := credential(t)
	if err != nil {
		return "", fmt.Errorf("create azure credential: %w", err)
	}
	client, err := armappcontainers.NewContainerAppsClient(t.SubscriptionID, cred, nil)
	if err != nil {
		return "", fmt.Errorf("create container apps client: %w", err)
	}

	// Start from the current app, so env vars, resources and probes are kept
	current, err := client.Get(ctx, t.ResourceGroup, t.ContainerApp, nil)
	if err != nil {
		return "", fmt.Errorf("get container app %s: %w", t.ContainerApp, err)
	}
	update, err := azure.UpdateForImage(current.ContainerApp, image, int32(config.ServingPort))
	if err != nil {
		return "", fmt.Errorf("container app %s: %w", t.ContainerApp, err)
	}
	poller, err := client.BeginUpdate(ctx, t.ResourceGroup, t.ContainerApp, update, nil)
	if err != nil {
		return "", fmt.Errorf("start update for container app %s: %w", t.ContainerApp, err)
	}
	updated, err := poller.PollUntilDone(ctx, nil)
	if err != nil {
		return "", fmt.Errorf("update container app %s: %w", t.ContainerApp, err)
	}
	appURL, err := azure.URL(updated.ContainerApp)
	if err != nil {
		return "", fmt.Errorf("container app %s: %w", t.ContainerApp, err)
	}
	fmt.Printf("Deployed %s to %s\n", image, appURL)

	report, err := smoke.TestURL(ctx, appURL, testImages, modelVersion)
	if err != nil {
		return "", fmt.Errorf("deployed %s to %s, but the app is not serving it correctly "+
			"(logs: az containerapp logs show -g %s -n %s): %w",
			image, appURL, t.ResourceGroup, t.ContainerApp, err)
	}
	fmt.Println(report)
	return appURL, nil
}

// The managed identity's credential, fed with GitHub OIDC tokens of this workflow run
func credential(t Target) (azcore.TokenCredential, error) {
	return azure.Credential(t.TenantID, t.ClientID, func(ctx context.Context) (string, error) {
		requestURL, err := t.OidcRequestURL.Plaintext(ctx)
		if err != nil {
			return "", fmt.Errorf("read OIDC request URL: %w", err)
		}
		requestToken, err := t.OidcRequestToken.Plaintext(ctx)
		if err != nil {
			return "", fmt.Errorf("read OIDC request token: %w", err)
		}
		return azure.GitHubOIDCToken(ctx, http.DefaultClient, requestURL, requestToken)
	})
}
