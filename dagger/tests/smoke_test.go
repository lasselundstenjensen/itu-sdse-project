package tests

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"dagger/vial-pipeline/smoke"
)

func TestTesterRunWaitsForServiceAndChecksEndpoints(t *testing.T) {
	healthCalls := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, request *http.Request) {
		switch request.URL.Path {
		case "/health":
			healthCalls++
			if healthCalls == 1 {
				http.Error(w, `{"status":"loading"}`, http.StatusServiceUnavailable)
				return
			}
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case "/version":
			_, _ = w.Write([]byte(`{"model_version":"7"}`))
		case "/infer":
			if request.Method != http.MethodPost {
				t.Errorf("/infer method = %s, want POST", request.Method)
			}
			if request.Header.Get("Content-Type") != "application/json" {
				t.Errorf("/infer content type = %q", request.Header.Get("Content-Type"))
			}
			var payload map[string][]string
			if err := json.NewDecoder(request.Body).Decode(&payload); err != nil {
				t.Errorf("decode /infer payload: %v", err)
			}
			if got := payload["instances"]; len(got) != 1 || got[0] != "aW1hZ2U=" {
				t.Errorf("/infer instances = %v", got)
			}
			_, _ = w.Write([]byte(`{"predictions":[1]}`))
		case "/drift":
			_, _ = w.Write([]byte(`{"overall_drift_detected":false}`))
		default:
			http.NotFound(w, request)
		}
	}))
	defer server.Close()

	tester := smoke.New(server.URL)
	tester.Client = server.Client()
	tester.Interval = time.Millisecond

	report, err := tester.Run(
		context.Background(), smoke.Sample{Name: "vial.jpg", Base64: "aW1hZ2U="}, "7", 100*time.Millisecond,
	)
	if err != nil {
		t.Fatalf("Run() error = %v", err)
	}
	if healthCalls < 2 {
		t.Errorf("/health calls = %d, want retry after loading response", healthCalls)
	}
	if !strings.Contains(report, "Smoke test passed") {
		t.Errorf("report = %q, want success message", report)
	}
}

func TestTesterRunFailsForWrongModelVersion(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, request *http.Request) {
		switch request.URL.Path {
		case "/health":
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case "/version":
			_, _ = w.Write([]byte(`{"model_version":"old"}`))
		}
	}))
	defer server.Close()

	tester := smoke.New(server.URL)
	tester.Client = server.Client()
	tester.Interval = time.Millisecond

	_, err := tester.Run(context.Background(), smoke.Sample{Base64: "aW1hZ2U="}, "new", 5*time.Millisecond)
	if err == nil || !strings.Contains(err.Error(), "model version new") {
		t.Errorf("Run() error = %v, want model-version timeout", err)
	}
}

func TestTesterRunFailsWhenInferenceHasNoPredictions(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, request *http.Request) {
		switch request.URL.Path {
		case "/health":
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case "/infer":
			_, _ = w.Write([]byte(`{"confidence":0.9}`))
		}
	}))
	defer server.Close()

	tester := smoke.New(server.URL)
	tester.Client = server.Client()
	tester.Interval = time.Millisecond

	_, err := tester.Run(context.Background(), smoke.Sample{Base64: "aW1hZ2U="}, "", 100*time.Millisecond)
	if err == nil || !strings.Contains(err.Error(), "without predictions") {
		t.Errorf("Run() error = %v, want invalid inference response", err)
	}
}

func TestPickSample(t *testing.T) {
	t.Run("uses the first metadata filename", func(t *testing.T) {
		got, err := smoke.PickSample(
			[]string{"metadata.csv", "other.jpg"},
			"filename,class\nfirst.jpg,0\nsecond.jpg,1\n",
		)
		if err != nil || got != "first.jpg" {
			t.Errorf("PickSample() = %q, %v; want first.jpg, nil", got, err)
		}
	})

	t.Run("falls back to alphabetical JPEG", func(t *testing.T) {
		got, err := smoke.PickSample([]string{"z.jpg", "A.JPG", "notes.txt"}, "")
		if err != nil || got != "A.JPG" {
			t.Errorf("PickSample() = %q, %v; want A.JPG, nil", got, err)
		}
	})

	t.Run("fails without an image", func(t *testing.T) {
		if _, err := smoke.PickSample([]string{"notes.txt"}, ""); err == nil {
			t.Error("PickSample() error = nil, want error")
		}
	})
}

func TestModelVersion(t *testing.T) {
	for _, tt := range []struct {
		name string
		body string
		want string
	}{
		{name: "string version", body: `{"model_version":"12"}`, want: "12"},
		{name: "numeric version", body: `{"model_version":12}`, want: "12"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := smoke.ModelVersion([]byte(tt.body))
			if err != nil || got != tt.want {
				t.Errorf("ModelVersion() = %q, %v; want %q, nil", got, err, tt.want)
			}
		})
	}

	if _, err := smoke.ModelVersion([]byte(`{`)); err == nil {
		t.Error("ModelVersion() error = nil, want malformed JSON error")
	}
}
