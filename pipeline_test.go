// Example test
package main

import "testing"

//test image refference (owner and sha), should crash if either is empty and return an error message 
func TestImageRef(t *testing.T) {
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
			got, err := imageRef(tt.owner, tt.sha)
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

// Reference code from Lasses notes (DELETE at the end!!)
func TestPrintMyName(t *testing.T) {
    testCases := []struct {
        name        string
        value       string
        expectValue string
        expectFail  bool
    }{
        {"Valid response", "John Doe", "Hello, my name is John Doe.", false},
        {"Invalid response", "John Doe", "Hello, my name is .", true},
        {"Valid lower case name", "john doe", "Hello, my name is john doe.", false},
    }

    for _, tc := range testCases {
        t.Run(tc.name, func(t *testing.T) {
            out := PrintMyName(tc.value)
            if out != tc.expectValue && !tc.expectFail {
                t.Errorf("expected value: %s, got: %s, for name: '%s'", tc.expectValue, out, tc.value)
            }
        })
    }
}