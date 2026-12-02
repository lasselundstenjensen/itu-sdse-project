// Example test
package main

import "testing"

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