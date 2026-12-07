//go:build unit

package main

import "testing"

//test image refference (owner and sha), should crash if either is empty and return an error message 
func TestImageReference(t *testing.T) {
	testCases := []struct {
		name        string 
        owner       string
        sha         string
        expectValue        string
		expectError bool
	}{
		{"lowercases owner", "Mirka99", "mirka123", "ghcr.io/mirka99/model-serve:mirka123", false},
		{"already lowercase", "vince2", "password3", "ghcr.io/vince2/model-serve:password3", false},
        {"all uppercase", "JAN21", "sha4", "ghcr.io/jan21/model-serve:sha4", false},
		{"empty sha", "annaa77", "", "", true},
		{"empty owner", "", "abc123", "", true},
	}
	for _, tt := range testCases {
		t.Run(tt.name, func(t *testing.T) {
            // got = value we get from running the function
			got, err := imageReference(tt.owner, tt.sha)
            //check error is nil (nil = there was no error)
			if (err != nil) != tt.expectError {
				t.Fatalf("err = %v, expectError %v", err, tt.expectError)
			}
            
			if got != tt.expectValue {
				t.Errorf("got %q, expectValue %q", got, tt.expectValue)
			}
		})
	}
}

func TestShouldPublish(t *testing.T) {
	testCases := []struct {
		name        string
		event       string
		ref         string
		expectValue bool
	}{
		{"Push to main", "push", "refs/heads/main", true},
		{"Push to other branch than main", "push", "refs/heads/randombranch", false},
		{"Pull request on main", "pull_request", "refs/pull/<n>/merge", false},
		{"Local execution", "", "", false}, //go run pipeline.go locally should not publish
	}

	for _, tt := range testCases {
		t.Run(tt.name, func(t *testing.T) {
			out := shouldPublish(tt.event, tt.ref)

			if out != tt.expectValue {
				t.Errorf("expected %t, got %t", tt.expectValue, out)
			}
		})
	}
}