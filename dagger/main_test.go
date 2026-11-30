package main

import (
	"os"
	"path/filepath"
	"testing"
)

// TEST FUNCTIONS

// Creates a temporary file and uses the temp directory path to test dif path types
// Defines a table of test cases covering a real file, a direcory and a non-existent file
// Checks for each case that only existing regular file returns true
func TestCheckFileExists(t *testing.T) {
	tmpDir := t.TempDir()
	tempFile := filepath.Join(tmpDir, "sample.txt")
	if err := os.WriteFile(tempFile, []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}

	testCases := []struct {
		name        string
		path        string
		expectExist bool
	}{
		{
			name:        "Existing regular file should return true",
			path:        tempFile,
			expectExist: true,
		},
		{
			name:        "Directory should return false",
			path:        tmpDir,
			expectExist: false,
		},
		{
			name:        "Missing file should return false",
			path:        filepath.Join(tmpDir, "non_existent_file.txt"),
			expectExist: false,
		},
		{
			name:        "Path through a file (not a directory) should return false",
			path:        filepath.Join(tempFile, "child"),
			expectExist: false,
		},
		{
			name:        "Empty path should return false",
			path:        "",
			expectExist: false,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			exists := checkFileExists(tc.path)

			if exists != tc.expectExist {
				t.Errorf("expected file existence to be %v, got %v", tc.expectExist, exists)
			}
		})
	}
}

// Defines test cases for APP_ENV being set and being empty
// Uses t.Setenv for each subtest so environment changes stay isolated and clean up automatically
// Checks that APP_ENV is returned as-is or defaults to "development"
func TestGetEnvironmentMode(t *testing.T) {
	testCases := []struct {
		name         string
		envValue     string
		expectedMode string
	}{
		{
			name:         "Production mode flag set",
			envValue:     "production",
			expectedMode: "production",
		},
		{
			name:         "Empty flag defaults to development",
			envValue:     "",
			expectedMode: "development",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("APP_ENV", tc.envValue)

			mode := getAppEnvironment()

			if mode != tc.expectedMode {
				t.Errorf("expected mode %s, got %s", tc.expectedMode, mode)
			}
		})
	}
}

// Creates files with good, empty and missing content
// Checks that missingOutputs lists exactly the missing and the empty ones
func TestMissingOutputs(t *testing.T) {
	dir := t.TempDir()
	_ = os.WriteFile(filepath.Join(dir, "good.json"), []byte("{}"), 0o600)
	_ = os.WriteFile(filepath.Join(dir, "empty.json"), []byte(""), 0o600)

	testCases := []struct {
		name     string
		required []string
		expected []string
	}{
		{"All present returns nothing", []string{"good.json"}, nil},
		{"Missing file is reported", []string{"good.json", "gone.json"}, []string{"gone.json"}},
		{"Empty file is reported", []string{"empty.json"}, []string{"empty.json"}},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := missingOutputs(dir, tc.required)
			if len(got) != len(tc.expected) {
				t.Fatalf("got %v, want %v", got, tc.expected)
			}
			for i := range got {
				if got[i] != tc.expected[i] {
					t.Errorf("got %v, want %v", got, tc.expected)
				}
			}
		})
	}
}

// Writes files with valid, broken and no JSON content
// Checks that isValidJSONFile only accepts real JSON
func TestIsValidJSONFile(t *testing.T) {
	dir := t.TempDir()
	valid := filepath.Join(dir, "valid.json")
	broken := filepath.Join(dir, "broken.json")
	_ = os.WriteFile(valid, []byte(`{"f1_score": 0.9}`), 0o600)
	_ = os.WriteFile(broken, []byte(`{"f1_score": `), 0o600)

	testCases := []struct {
		name     string
		path     string
		expected bool
	}{
		{"Valid JSON returns true", valid, true},
		{"Broken JSON returns false", broken, false},
		{"Missing file returns false", filepath.Join(dir, "none.json"), false},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if got := isValidJSONFile(tc.path); got != tc.expected {
				t.Errorf("isValidJSONFile(%q) = %v, want %v", tc.path, got, tc.expected)
			}
		})
	}
}

// Builds a fake output folder, then applies one problem per case
// Checks that validateOutputs only passes when everything is present and valid
func TestValidateOutputs(t *testing.T) {
	testCases := []struct {
		name      string
		breakIt   func(dir string) // damages the fake output folder, nil leaves it intact
		expectErr bool
	}{
		{
			name:      "Complete output passes",
			breakIt:   nil,
			expectErr: false,
		},
		{
			name: "Missing model fails",
			breakIt: func(dir string) {
				_ = os.RemoveAll(filepath.Join(dir, "models", "model"))
			},
			expectErr: true,
		},
		{
			name: "Missing weights fail",
			breakIt: func(dir string) {
				_ = os.Remove(filepath.Join(dir, "artifacts", "vial_cnn_model.pth"))
			},
			expectErr: true,
		},
		{
			name: "Empty JSON file fails",
			breakIt: func(dir string) {
				_ = os.WriteFile(filepath.Join(dir, "artifacts", "drift_baseline_stats.json"), []byte(""), 0o600)
			},
			expectErr: true,
		},
		{
			name: "Corrupt JSON fails",
			breakIt: func(dir string) {
				_ = os.WriteFile(filepath.Join(dir, "artifacts", "model_results.json"), []byte("{oops"), 0o600)
			},
			expectErr: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			// Start every case from a complete, valid output folder
			dir := t.TempDir()
			_ = os.MkdirAll(filepath.Join(dir, "models", "model"), 0o755)
			_ = os.MkdirAll(filepath.Join(dir, "artifacts"), 0o755)
			_ = os.WriteFile(filepath.Join(dir, "models", "model", "MLmodel"), []byte("x"), 0o600)
			_ = os.WriteFile(filepath.Join(dir, "artifacts", "vial_cnn_model.pth"), []byte("x"), 0o600)
			for _, f := range []string{"model_results.json", "drift_baseline_stats.json", "image_statistics.json"} {
				_ = os.WriteFile(filepath.Join(dir, "artifacts", f), []byte("{}"), 0o600)
			}

			if tc.breakIt != nil {
				tc.breakIt(dir)
			}

			err := validateOutputs(dir)
			if (err != nil) != tc.expectErr {
				t.Errorf("expectErr=%v, got %v", tc.expectErr, err)
			}
		})
	}
}
