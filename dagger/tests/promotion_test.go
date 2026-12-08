package tests

import (
	"testing"

	"dagger/vial-pipeline/promotion"
)

func TestShouldDeploy(t *testing.T) {
	tests := []struct {
		name        string
		decision    promotion.Decision
		forceDeploy bool
		wantDeploy  bool
		wantReason  string
	}{
		{
			name:       "first model becomes production",
			decision:   promotion.Decision{Promoted: true, After: "1"},
			wantDeploy: true,
			wantReason: "No model in production yet: version 1 becomes Production.",
		},
		{
			name:       "better candidate replaces production",
			decision:   promotion.Decision{Promoted: true, Before: "3", After: "4"},
			wantDeploy: true,
			wantReason: "New model is better: version 4 replaces version 3 as Production.",
		},
		{
			name:       "production stays when candidate is not promoted",
			decision:   promotion.Decision{Before: "4", After: "4"},
			wantDeploy: false,
			wantReason: "Production model (version 4) is at least as good: nothing to deploy.",
		},
		{
			name:        "force deploy keeps current production model",
			decision:    promotion.Decision{Before: "4", After: "4"},
			forceDeploy: true,
			wantDeploy:  true,
			wantReason:  "Production model (version 4) is kept, but a deploy was forced.",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotDeploy, gotReason := promotion.ShouldDeploy(tt.decision, tt.forceDeploy)

			if gotDeploy != tt.wantDeploy {
				t.Errorf("ShouldDeploy() deploy = %v, want %v", gotDeploy, tt.wantDeploy)
			}
			if gotReason != tt.wantReason {
				t.Errorf("ShouldDeploy() reason = %q, want %q", gotReason, tt.wantReason)
			}
		})
	}
}
