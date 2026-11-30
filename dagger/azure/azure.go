// Package azure holds the pipeline's Azure logic: logging in as the managed identity
// with GitHub's OIDC token, getting a push token for the container registry (ACR), and
// preparing the Container App update for a new image. The Dagger functions Publish and
// Deploy (hosting.go) use it; it has no Dagger dependency, so it can be tested with
// net/http/httptest and fake credentials.
package azure

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"

	"github.com/Azure/azure-sdk-for-go/sdk/azcore"
	"github.com/Azure/azure-sdk-for-go/sdk/azcore/policy"
	"github.com/Azure/azure-sdk-for-go/sdk/azcore/to"
	"github.com/Azure/azure-sdk-for-go/sdk/azidentity"
	"github.com/Azure/azure-sdk-for-go/sdk/resourcemanager/appcontainers/armappcontainers/v3"
)

// The audience Azure expects in GitHub's OIDC token
const TokenAudience = "api://AzureADTokenExchange"

// Ask GitHub's OIDC endpoint (ACTIONS_ID_TOKEN_REQUEST_URL, called with
// ACTIONS_ID_TOKEN_REQUEST_TOKEN) for a token that Azure accepts
func GitHubOIDCToken(ctx context.Context, client *http.Client, requestURL, requestToken string) (string, error) {
	u, err := url.Parse(requestURL)
	if err != nil {
		return "", fmt.Errorf("parse OIDC request URL: %w", err)
	}
	q := u.Query()
	q.Set("audience", TokenAudience)
	u.RawQuery = q.Encode()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("Authorization", "Bearer "+requestToken)

	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return "", fmt.Errorf("GitHub OIDC endpoint returned %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var payload struct {
		Value string `json:"value"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return "", fmt.Errorf("decode OIDC token: %w", err)
	}
	if payload.Value == "" {
		return "", fmt.Errorf("GitHub OIDC endpoint returned an empty token")
	}
	return payload.Value, nil
}

// The managed identity's credential: Azure trades each GitHub OIDC token from
// assertion for an access token
func Credential(
	tenantID, clientID string, assertion func(context.Context) (string, error),
) (azcore.TokenCredential, error) {
	return azidentity.NewClientAssertionCredential(tenantID, clientID, assertion, nil)
}

// Exchange an Entra ID token for an ACR refresh token, the password for pushing images
// (user name 00000000-0000-0000-0000-000000000000)
func ACRRefreshToken(
	ctx context.Context, client *http.Client, cred azcore.TokenCredential, tenantID, registry string,
) (string, error) {
	aadToken, err := cred.GetToken(ctx, policy.TokenRequestOptions{
		Scopes: []string{"https://management.azure.com/.default"},
	})
	if err != nil {
		return "", fmt.Errorf("acquire Entra ID token: %w", err)
	}

	form := url.Values{
		"grant_type":   {"access_token"},
		"service":      {registry},
		"tenant":       {tenantID},
		"access_token": {aadToken.Token},
	}
	exchangeURL := fmt.Sprintf("https://%s/oauth2/exchange", registry)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, exchangeURL, strings.NewReader(form.Encode()))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")

	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return "", fmt.Errorf("ACR exchange returned %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var payload struct {
		RefreshToken string `json:"refresh_token"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return "", fmt.Errorf("decode ACR refresh token: %w", err)
	}
	if payload.RefreshToken == "" {
		return "", fmt.Errorf("ACR exchange returned an empty refresh token")
	}
	return payload.RefreshToken, nil
}

// The update that points an app at a new image and sends ingress traffic to port.
// Starts from the app's current settings, so env vars, resources and probes are kept.
func UpdateForImage(
	current armappcontainers.ContainerApp, image string, port int32,
) (armappcontainers.ContainerApp, error) {
	if current.Properties == nil || current.Properties.Template == nil || len(current.Properties.Template.Containers) == 0 {
		return armappcontainers.ContainerApp{}, fmt.Errorf("the container app has no containers configured")
	}
	if current.Properties.Configuration == nil || current.Properties.Configuration.Ingress == nil {
		return armappcontainers.ContainerApp{}, fmt.Errorf("the container app has no ingress configured")
	}

	ingress := current.Properties.Configuration.Ingress
	template := current.Properties.Template
	ingress.TargetPort = to.Ptr(port)
	template.Containers[0].Image = to.Ptr(image)

	return armappcontainers.ContainerApp{
		Properties: &armappcontainers.ContainerAppProperties{
			Configuration: &armappcontainers.Configuration{Ingress: ingress},
			Template:      template,
		},
	}, nil
}

// The app's public URL (https://<ingress FQDN>)
func URL(app armappcontainers.ContainerApp) (string, error) {
	if app.Properties == nil || app.Properties.Configuration == nil ||
		app.Properties.Configuration.Ingress == nil || app.Properties.Configuration.Ingress.Fqdn == nil {
		return "", fmt.Errorf("the container app returned no ingress FQDN")
	}
	return "https://" + strings.TrimSpace(*app.Properties.Configuration.Ingress.Fqdn), nil
}
