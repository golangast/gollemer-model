// Part 2 — the Fortune 500: four workers, three verdicts.
//
// Part 2 of the series grows the startup into a corporation:
// a Director joins the chain of command, workers take random
// sick days (Dropout), and the CEO stops answering yes-or-no
// and instead holds a Final Vote between three categories —
// VIP, General, or Banned. Softmax is the "Voice of Reason"
// that turns the boardroom shouting match into clean
// percentages.
//
// The article tells that story in snippets and links its
// runnable examples out to the Go Playground, so this
// program is assembled from the article's own Phase 4
// snippets, with the article's own numbers: input lowered
// to 1.0 for stability, the correct answer is "General"
// (targets 0, 1, 0), learning rate dialed back to 0.01,
// four workers, and a trust table whose rows are the three
// verdicts. It trains for the series' usual 100 rounds and
// reports the vote every 20, the cadence of the article's
// Dropout snippet.
//
// Run it:
//
//	go run ./build-your-own/part2
package main

import (
	"fmt"
	"math"
)

func main() {
	input := 1.0 // Lowered input slightly for stability

	targets := []float64{0.0, 1.0, 0.0} // The truth: this one is "General"
	learningRate := 0.01                // Dialed back the "overreaction"

	// 4 Workers, 3 Category Outputs
	w1 := []float64{0.1, 0.2, 0.3, 0.4}

	w2 := [][]float64{
		{0.1, 0.1, 0.1, 0.1}, // VIP
		{0.2, 0.2, 0.2, 0.2}, // General
		{0.3, 0.3, 0.3, 0.3}, // Banned
	}

	names := []string{"VIP", "General", "Banned"}

	fmt.Println("Starting Training...")

	for epoch := 0; epoch < 100; epoch++ {

		// --- 1. FORWARD PASS ---
		// The Workers report. Notice the for loop: this is the
		// Bureaucracy arriving — too many employees to do the
		// math by hand anymore.
		worker_outs := make([]float64, 4)
		for i := 0; i < 4; i++ {
			worker_outs[i] = ReLU(input * w1[i])
		}

		// The Directors turn the workers' reports into raw
		// scores for each category.
		raw_scores := make([]float64, 3)
		for i := 0; i < 3; i++ {
			for j := 0; j < 4; j++ {
				raw_scores[i] += worker_outs[j] * w2[i][j]
			}
		}

		// Apply the "Voice of Reason"
		predictions := Softmax(raw_scores)

		if epoch%20 == 0 {
			fmt.Printf("Epoch %d: VIP %.2f%% | General %.2f%% | Banned %.2f%%\n",
				epoch, predictions[0]*100, predictions[1]*100, predictions[2]*100)
		}

		// --- 2. BACKWARD PASS ---
		// Data went up; now the blame comes down, one
		// category at a time.
		for i := 0; i < 3; i++ {
			// With Softmax, the loss is just (Prediction % - Target %)
			loss := predictions[i] - targets[i]

			for j := 0; j < 4; j++ {
				// Update Layer 2 (Trust)
				w2_grad := loss * worker_outs[j]
				w2[i][j] -= learningRate * w2_grad

				// Update Layer 1 (Workers)
				l1_error := (loss * w2[i][j]) * ReLUDerivative(input*w1[j])
				w1[j] -= learningRate * (l1_error * input)
			}
		}
	}

	// One last vote, with the trained trust table.
	worker_outs := make([]float64, 4)
	for i := 0; i < 4; i++ {
		worker_outs[i] = ReLU(input * w1[i])
	}
	raw_scores := make([]float64, 3)
	for i := 0; i < 3; i++ {
		for j := 0; j < 4; j++ {
			raw_scores[i] += worker_outs[j] * w2[i][j]
		}
	}
	predictions := Softmax(raw_scores)

	best := 0
	for i := range predictions {
		if predictions[i] > predictions[best] {
			best = i
		}
	}
	fmt.Printf("Final Vote: VIP %.2f%% | General %.2f%% | Banned %.2f%% — the CEO says: %s\n",
		predictions[0]*100, predictions[1]*100, predictions[2]*100, names[best])
}

// Softmax turns raw scores into "Confidence Percentages" (0.0 to 1.0).
// We subtract the biggest score from every score first —
// this prevents the numbers from exploding into NaN.
func Softmax(scores []float64) []float64 {
	var max float64
	for _, s := range scores {
		if s > max {
			max = s
		}
	}

	probabilities := make([]float64, len(scores))
	total := 0.0
	for i, s := range scores {
		// Use math.Exp to make scores positive and "competitive"
		probabilities[i] = math.Exp(s - max)
		total += probabilities[i]
	}

	for i := range probabilities {
		probabilities[i] /= total
	}

	return probabilities
}

// ReLU is the Filter from Part 1: only positive reports get through.
func ReLU(x float64) float64 {
	if x < 0 {
		return 0
	}
	return x
}

// ReLUDerivative tells the blame whether the gate was open.
func ReLUDerivative(x float64) float64 {
	if x <= 0 {
		return 0
	}
	return 1
}
