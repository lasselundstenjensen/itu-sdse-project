package tests

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	"dagger/vial-pipeline/azure"

	"github.com/Azure/azure-sdk-for-go/sdk/azcore"
	"github.com/Azure/azure-sdk-for-go/sdk/azcore/policy"
	"github.com/Azure/azure-sdk-for-go/sdk/azcore/to"
	"github.com/Azure/azure-sdk-for-go/sdk/resourcemanager/appcontainers/armappcontainers/v3"
)

type fakeCredential struct {
	token string
	err   error
}

func (c fakeCredential) GetToken(context.Context, policy.TokenRequestOptions) (azcore.AccessToken, error) {
	if c.err != nil {
		return azcore.AccessToken{}, c.err
	}
	return azcore.AccessToken{Token: c.token, ExpiresOn: time.Now().Add(time.Hour)}, nil
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(request *http.Request) (*http.Response, error) {
	return f(request)
}

func TestGitHubOIDCToken(t *testing.T) {
	t.Run("returns token with Azure audience and bearer authorization", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, request *http.Request) {
			if request.URL.Query().Get("audience") != azure.TokenAudience {
				t.Errorf("audience = %q, want %q", request.URL.Query().Get("audience"), azure.TokenAudience)
			}
			if request.Header.Get("Authorization") != "Bearer request-token" {
				t.Errorf("authorization = %q", request.Header.Get("Authorization"))
			}
			_, _ = w.Write([]byte(`{"value":"github-oidc-token"}`))
		}))
		defer server.Close()

		got, err := azure.GitHubOIDCToken(context.Background(), server.Client(), server.URL, "request-token")
		if err != nil {
			t.Fatalf("GitHubOIDCToken() error = %v", err)
		}
		if got != "github-oidc-token" {
			t.Errorf("GitHubOIDCToken() = %q, want github-oidc-token", got)
		}
	})

	for _, tt := range []struct {
		name string
		body string
	}{
		{name: "missing token", body: `{}`},
		{name: "invalid JSON", body: `{`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				_, _ = w.Write([]byte(tt.body))
			}))
			defer server.Close()

			if _, err := azure.GitHubOIDCToken(context.Background(), server.Client(), server.URL, "request-token"); err == nil {
				t.Error("GitHubOIDCToken() error = nil, want error")
			}
		})
	}

	t.Run("reports a failed GitHub response", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			http.Error(w, "not allowed", http.StatusUnauthorized)
		}))
		defer server.Close()

		if _, err := azure.GitHubOIDCToken(context.Background(), server.Client(), server.URL, "request-token"); err == nil {
			t.Error("GitHubOIDCToken() error = nil, want error")
		}
	})
}

func TestACRRefreshToken(t *testing.T) {
	client := &http.Client{Transport: roundTripFunc(func(request *http.Request) (*http.Response, error) {
		if request.Method != http.MethodPost {
			t.Errorf("method = %s, want POST", request.Method)
		}
		if request.URL.String() != "https://example.azurecr.io/oauth2/exchange" {
			t.Errorf("URL = %s", request.URL)
		}
		body, _ := io.ReadAll(request.Body)
		form, _ := url.ParseQuery(string(body))
		if form.Get("access_token") != "entra-token" || form.Get("tenant") != "tenant-id" {
			t.Errorf("unexpected ACR exchange form: %s", form.Encode())
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Body:       io.NopCloser(bytes.NewBufferString(`{"refresh_token":"acr-token"}`)),
			Header:     make(http.Header),
		}, nil
	})}

	got, err := azure.ACRRefreshToken(
		context.Background(), client, fakeCredential{token: "entra-token"}, "tenant-id", "example.azurecr.io",
	)
	if err != nil {
		t.Fatalf("ACRRefreshToken() error = %v", err)
	}
	if got != "acr-token" {
		t.Errorf("ACRRefreshToken() = %q, want acr-token", got)
	}
}

func TestUpdateForImage(t *testing.T) {
	current := armappcontainers.ContainerApp{
		Properties: &armappcontainers.ContainerAppProperties{
			Configuration: &armappcontainers.Configuration{
				Ingress: &armappcontainers.Ingress{TargetPort: to.Ptr(int32(5001))},
			},
			Template: &armappcontainers.Template{
				Containers: []*armappcontainers.Container{{Image: to.Ptr("old-image")}},
			},
		},
	}

	updated, err := azure.UpdateForImage(current, "new-image", 5001)
	if err != nil {
		t.Fatalf("UpdateForImage() error = %v", err)
	}
	if *updated.Properties.Template.Containers[0].Image != "new-image" {
		t.Errorf("image = %q, want new-image", *updated.Properties.Template.Containers[0].Image)
	}
	if *updated.Properties.Configuration.Ingress.TargetPort != 5001 {
		t.Errorf("target port = %d, want 5001", *updated.Properties.Configuration.Ingress.TargetPort)
	}
}

func TestUpdateForImageRejectsIncompleteApp(t *testing.T) {
	for _, app := range []armappcontainers.ContainerApp{
		{},
		{Properties: &armappcontainers.ContainerAppProperties{Template: &armappcontainers.Template{}}},
		{Properties: &armappcontainers.ContainerAppProperties{Template: &armappcontainers.Template{Containers: []*armappcontainers.Container{{}}}}},
	} {
		if _, err := azure.UpdateForImage(app, "new-image", 5001); err == nil {
			t.Error("UpdateForImage() error = nil, want error")
		}
	}
}

func TestURL(t *testing.T) {
	app := armappcontainers.ContainerApp{
		Properties: &armappcontainers.ContainerAppProperties{
			Configuration: &armappcontainers.Configuration{
				Ingress: &armappcontainers.Ingress{Fqdn: to.Ptr(" service.example.com ")},
			},
		},
	}

	got, err := azure.URL(app)
	if err != nil {
		t.Fatalf("URL() error = %v", err)
	}
	if got != "https://service.example.com" {
		t.Errorf("URL() = %q, want https://service.example.com", got)
	}

	if _, err := azure.URL(armappcontainers.ContainerApp{}); err == nil {
		t.Error("URL() error = nil, want error for app without ingress FQDN")
	}
}

func TestACRRefreshTokenReportsCredentialFailure(t *testing.T) {
	_, err := azure.ACRRefreshToken(
		context.Background(), http.DefaultClient, fakeCredential{err: io.EOF}, "tenant-id", "example.azurecr.io",
	)
	if err == nil || !strings.Contains(err.Error(), "acquire Entra ID token") {
		t.Errorf("ACRRefreshToken() error = %v, want credential failure", err)
	}
}

func TestACRRefreshTokenReportsExchangeFailure(t *testing.T) {
	client := &http.Client{Transport: roundTripFunc(func(_ *http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusUnauthorized,
			Body:       io.NopCloser(bytes.NewBufferString("registry denied access")),
			Header:     make(http.Header),
		}, nil
	})}

	_, err := azure.ACRRefreshToken(
		context.Background(), client, fakeCredential{token: "entra-token"}, "tenant-id", "example.azurecr.io",
	)
	if err == nil || !strings.Contains(err.Error(), "ACR exchange returned 401") {
		t.Errorf("ACRRefreshToken() error = %v, want ACR exchange failure", err)
	}
}
