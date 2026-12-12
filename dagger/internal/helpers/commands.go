// helpers contain pipeline logic that can be tested without Dagger
package helpers

import "strconv"

// TrainArgs returns the command that trains the model for the given
// number of epochs
func TrainArgs(epochs int) []string {
	return []string{
		"python",
		"-m",
		"vial_classifier.training.cli",
		"--num_epochs",
		strconv.Itoa(epochs),
	}
}
