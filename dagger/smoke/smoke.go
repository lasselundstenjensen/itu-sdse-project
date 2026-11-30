// Package smoke smoke-tests the serving app: a serving image started as a service
// (TestImage, before it is pushed) or a deployed app (TestURL, after a deploy). The
// checks are plain HTTP calls (Tester): wait for /health (and, after a deploy, for the
// expected model version on /version), send one test image to /infer, and check that
// /version and /drift answer. Tester can be tested with net/http/httptest.
package smoke

import (
	"bytes"
	"context"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"time"

	"dagger/vial-pipeline/config"
	"dagger/vial-pipeline/internal/dagger"
)

var dag = dagger.Connect()

const (
	// How long a serving container may take to load the model
	StartTimeout = 3 * time.Minute
	// How long a deployed app may take to serve the new model (new revision + model load)
	DeployTimeout = 10 * time.Minute
)

// Start a serving image as a service and check its endpoints
func TestImage(ctx context.Context, image *dagger.Container, testImages *dagger.Directory) (string, error) {
	sample, err := LoadSample(ctx, testImages)
	if err != nil {
		return "", err
	}
	service, err := image.
		WithExposedPort(config.ServingPort).
		AsService(dagger.ContainerAsServiceOpts{UseEntrypoint: true}).
		Start(ctx)
	if err != nil {
		return "", fmt.Errorf("the serving container did not start: %w", err)
	}
	defer service.Stop(ctx)
	url, err := service.Endpoint(ctx, dagger.ServiceEndpointOpts{Port: config.ServingPort, Scheme: "http"})
	if err != nil {
		return "", err
	}
	return New(url).Run(ctx, sample, "", StartTimeout)
}

// Wait until a deployed app serves modelVersion (if given), then check its endpoints
func TestURL(ctx context.Context, url string, testImages *dagger.Directory, modelVersion string) (string, error) {
	sample, err := LoadSample(ctx, testImages)
	if err != nil {
		return "", err
	}
	return New(url).Run(ctx, sample, modelVersion, DeployTimeout)
}

// The test image to send from a test-image folder, base64-encoded
func LoadSample(ctx context.Context, dir *dagger.Directory) (Sample, error) {
	entries, err := dir.Entries(ctx)
	if err != nil {
		return Sample{}, err
	}
	metadata := ""
	if slices.Contains(entries, MetadataFile) {
		if metadata, err = dir.File(MetadataFile).Contents(ctx); err != nil {
			return Sample{}, err
		}
	}
	name, err := PickSample(entries, metadata)
	if err != nil {
		return Sample{}, err
	}
	// Encoded in a container: file contents come back as text, which would mangle JPEG bytes
	encoded, err := dag.Container().
		From(config.AlpineImage).
		WithFile("/sample", dir.File(name)).
		WithExec([]string{"sh", "-c", "base64 /sample | tr -d '\\n' > /sample.b64"}).
		File("/sample.b64").
		Contents(ctx)
	if err != nil {
		return Sample{}, err
	}
	return Sample{Name: name, Base64: encoded}, nil
}

// The test image sent to /infer
type Sample struct {
	Name   string
	Base64 string
}

// The file in a test-image folder that lists the images (filename, class)
const MetadataFile = "metadata.csv"

// The test image to send: the first row of the folder's metadata.csv (pass its contents,
// or "" if there is none), else the first .jpg by name
func PickSample(entries []string, metadataCSV string) (string, error) {
	if metadataCSV != "" {
		return FirstFilename(metadataCSV)
	}
	if name := FirstJPEG(entries); name != "" {
		return name, nil
	}
	return "", fmt.Errorf("no test image found")
}

// The filename column of the first row of a metadata.csv
func FirstFilename(metadata string) (string, error) {
	rows, err := csv.NewReader(strings.NewReader(metadata)).ReadAll()
	if err != nil {
		return "", fmt.Errorf("unreadable metadata.csv: %w", err)
	}
	if len(rows) < 2 {
		return "", fmt.Errorf("metadata.csv has no rows")
	}
	column := slices.Index(rows[0], "filename")
	if column < 0 {
		return "", fmt.Errorf("metadata.csv has no filename column")
	}
	return rows[1][column], nil
}

// The first .jpg file name in alphabetical order, or "" if there is none
func FirstJPEG(entries []string) string {
	var jpegs []string
	for _, e := range entries {
		if strings.HasSuffix(strings.ToLower(e), ".jpg") {
			jpegs = append(jpegs, e)
		}
	}
	slices.Sort(jpegs)
	if len(jpegs) == 0 {
		return ""
	}
	return jpegs[0]
}

// The model_version field of a /version answer; MLflow versions may come as numbers
func ModelVersion(body []byte) (string, error) {
	var answer struct {
		ModelVersion json.RawMessage `json:"model_version"`
	}
	if err := json.Unmarshal(body, &answer); err != nil {
		return "", fmt.Errorf("unreadable /version answer %s", short(body))
	}
	return strings.Trim(string(answer.ModelVersion), `"`), nil
}

// Checks the endpoints of one serving app
type Tester struct {
	BaseURL  string
	Client   *http.Client
	Interval time.Duration // between attempts while waiting
	report   strings.Builder
}

func New(baseURL string) *Tester {
	return &Tester{
		BaseURL:  strings.TrimRight(baseURL, "/"),
		Client:   &http.Client{Timeout: 60 * time.Second},
		Interval: 5 * time.Second,
	}
}

// Wait for /health (and the model version, if given), then check /infer, /version and
// /drift. Returns a report of what each endpoint answered.
func (t *Tester) Run(
	ctx context.Context, sample Sample, modelVersion string, timeout time.Duration,
) (string, error) {
	if err := t.waitFor(ctx, "/health to answer 200", timeout, t.healthy); err != nil {
		return "", err
	}
	if modelVersion != "" {
		serving := func(ctx context.Context) (string, bool) { return t.servesVersion(ctx, modelVersion) }
		if err := t.waitFor(ctx, "model version "+modelVersion, timeout, serving); err != nil {
			return "", err
		}
	}
	if err := t.checkInfer(ctx, sample); err != nil {
		return "", err
	}
	for _, path := range []string{"/version", "/drift"} {
		if _, err := t.expectOK(ctx, http.MethodGet, path, nil); err != nil {
			return "", err
		}
	}
	t.logf("Smoke test passed")
	return t.report.String(), nil
}

// Call check until it reports done, or fail after timeout. check returns what it saw.
func (t *Tester) waitFor(
	ctx context.Context, what string, timeout time.Duration,
	check func(context.Context) (string, bool),
) error {
	deadline := time.Now().Add(timeout)
	for {
		seen, done := check(ctx)
		if done {
			return nil
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("waited %s for %s (last: %s)", timeout, what, seen)
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(t.Interval):
		}
	}
}

func (t *Tester) healthy(ctx context.Context) (string, bool) {
	status, body, err := t.call(ctx, http.MethodGet, "/health", nil)
	if err != nil {
		return err.Error(), false
	}
	if status != http.StatusOK {
		return fmt.Sprintf("HTTP %d %s", status, short(body)), false
	}
	t.logf("/health: %s", short(body))
	return "", true
}

func (t *Tester) servesVersion(ctx context.Context, expected string) (string, bool) {
	status, body, err := t.call(ctx, http.MethodGet, "/version", nil)
	if err != nil {
		return err.Error(), false
	}
	if status != http.StatusOK {
		return fmt.Sprintf("HTTP %d %s", status, short(body)), false
	}
	version, err := ModelVersion(body)
	if err != nil {
		return err.Error(), false
	}
	if version != expected {
		return "model version " + version, false
	}
	t.logf("serving model version %s", version)
	return "", true
}

// POST the sample to /infer as base64 JSON (the contract of /invocations)
func (t *Tester) checkInfer(ctx context.Context, sample Sample) error {
	payload := map[string][]string{"instances": {sample.Base64}}
	body, err := t.expectOK(ctx, http.MethodPost, "/infer", payload)
	if err != nil {
		return err
	}
	if !bytes.Contains(body, []byte(`"predictions"`)) {
		return fmt.Errorf("/infer answered without predictions: %s", short(body))
	}
	return nil
}

// Call an endpoint that must answer 200 and return its body
func (t *Tester) expectOK(ctx context.Context, method, path string, payload any) ([]byte, error) {
	status, body, err := t.call(ctx, method, path, payload)
	if err != nil {
		return nil, fmt.Errorf("%s %s: %w", method, path, err)
	}
	if status != http.StatusOK {
		return nil, fmt.Errorf("%s %s: HTTP %d %s", method, path, status, short(body))
	}
	t.logf("%s %s: %s", method, path, short(body))
	return body, nil
}

func (t *Tester) call(ctx context.Context, method, path string, payload any) (int, []byte, error) {
	var reqBody io.Reader
	if payload != nil {
		data, err := json.Marshal(payload)
		if err != nil {
			return 0, nil, err
		}
		reqBody = bytes.NewReader(data)
	}
	req, err := http.NewRequestWithContext(ctx, method, t.BaseURL+path, reqBody)
	if err != nil {
		return 0, nil, err
	}
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := t.Client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	return resp.StatusCode, body, err
}

func (t *Tester) logf(format string, args ...any) {
	fmt.Fprintf(&t.report, format+"\n", args...)
}

// At most 300 characters of an answer, for reports and errors
func short(body []byte) string {
	text := strings.TrimSpace(string(body))
	if len(text) > 300 {
		return text[:300] + "..."
	}
	return text
}
