//go:build deployment

package main

import (
	"testing"
	"os"
	"net/http"
	"time"
)

func TestDeployedEndpoints(t *testing.T) {

	// Get the MODEL_URL without it the test is skipped
	url := os.Getenv("MODEL_URL")
	if url == "" {
		t.Skip("MODEL_URL not set")
	}

	// Wait until /health returns 200 (the server is running)
	ready := false
	for i := 0; i < 30; i++ { // 30 tries x 10 seconds = 5 minutes

		// send a GET request to /health to check if the server is up
		resp, err := http.Get(url + "/health")
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == 200 {
				ready = true
				break
			}
		}
		time.Sleep(10 * time.Second)
	}
	if !ready {
		t.Fatal("server was not healthy after 5 minutes")
	}

	// Check the different endpoints and their expected status codes
	testCases := []struct {
		name         string
		path         string
		expectStatus int
	}{
		{"health", "/health", 200},
		{"version", "/version", 200},
		{"drift", "/drift", 200},
		{"unknown endpoint", "/unknown", 404},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			resp, err := http.Get(url + tc.path)
			if err != nil {
				t.Fatalf("request failed: %v", err)
			}
			resp.Body.Close()

			if resp.StatusCode != tc.expectStatus {
				t.Errorf("expected status %d, got %d", tc.expectStatus, resp.StatusCode)
			}
		})
	}
}