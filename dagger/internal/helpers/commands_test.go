package helpers

import (
	"slices"
	"testing"
)

func TestTrainArgs(t *testing.T) {
	testCases := []struct {
		name   string
		epochs int
		want   []string
	}{
		{
			name:   "default epochs",
			epochs: 10,
			want:   []string{"python", "-m", "vial_classifier.training.cli", "--num_epochs", "10"},
		},
		{
			name:   "single epoch",
			epochs: 1,
			want:   []string{"python", "-m", "vial_classifier.training.cli", "--num_epochs", "1"},
		},
		{
			name:   "large number",
			epochs: 250,
			want:   []string{"python", "-m", "vial_classifier.training.cli", "--num_epochs", "250"},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := TrainArgs(tc.epochs)
			if !slices.Equal(got, tc.want) {
				t.Errorf("TrainArgs(%d) = %v; want %v", tc.epochs, got, tc.want)
			}
		})
	}
}
