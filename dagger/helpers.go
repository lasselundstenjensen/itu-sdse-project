package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

// HELPER FUNCTIONS

// Checks wether filePath points to an existing file and not a missing path or directory
// Any error from os.Stat (missing, permission denied, path through a file) counts as "no"
// Returns true only when the file exists and is not a directory
func checkFileExists(filePath string) bool {
	info, err := os.Stat(filePath)
	if err != nil {
		return false
	}
	return !info.IsDir()
}

// Reads the APP_ENV environment variable and returns it
// Falling back to "development" when APP_ENV is unset or empty
func getAppEnvironment() string {
	env := os.Getenv("APP_ENV")

	//if nothing was set, default to development
	if env == "" {
		return "development"
	}
	return env
}

var requiredOutputs = []string{
	"models/model",
	"artifacts/vial_cnn_model.pth",
	"artifacts/model_results.json",
	"artifacts/drift_baseline_stats.json",
	"artifacts/image_statistics.json",
}

// Checks that a path exists and is not empty
// A file must have a size above 0, a directory must contain at least one entry
func isNonEmpty(path string) bool {
	info, err := os.Stat(path)
	if err != nil {
		return false
	}
	if info.IsDir() {
		entries, err := os.ReadDir(path)
		return err == nil && len(entries) > 0
	}
	return info.Size() > 0
}

// Returns the entries of required that are missing or empty inside baseDir
func missingOutputs(baseDir string, required []string) []string {
	var missing []string
	for _, rel := range required {
		if !isNonEmpty(filepath.Join(baseDir, rel)) {
			missing = append(missing, rel)
		}
	}
	return missing
}

// Reads a file and returns true only if its content is valid JSON
func isValidJSONFile(path string) bool {
	data, err := os.ReadFile(path)
	return err == nil && json.Valid(data)
}

// Checks the exported output folder after training
// Fails if a required output is missing or empty, or if a JSON output is corrupt
func validateOutputs(baseDir string) error {
	if missing := missingOutputs(baseDir, requiredOutputs); len(missing) > 0 {
		return fmt.Errorf("missing or empty outputs: %v", missing)
	}
	for _, rel := range requiredOutputs {
		if filepath.Ext(rel) == ".json" && !isValidJSONFile(filepath.Join(baseDir, rel)) {
			return fmt.Errorf("invalid JSON output: %s", rel)
		}
	}
	return nil
}
