// Part 4 — the Generative Leap: giving the robot a personality.
//
// Part 4 of the series stops calculating and starts
// creating. The machine predicts one word, appends it to
// the sentence, and feeds the longer sentence back in — the
// Infinite Mirror. A Chaos Knob (Temperature) decides
// whether it plays the Dictator, always taking the top
// score, or the Drunk Poet, where anything can happen. And
// when it predicts "Lava" instead of "Mat," the Auditor
// (the Loss Function) sends a Correction Memo down the
// ladder.
//
// The article's printed code for this part is the cast
// itself: a single Worker (Neuron) who learns, and a floor
// of Middle Managers (a Layer) who filter reports through
// ReLU before passing them up. This program puts that cast
// to work. The article gives the Worker one job — if the
// boss gives them a 1.0, they should return a 1.0 — so the
// program trains him on exactly that. His starting weight
// (0.5) and learning rate (0.1) are Part 1's single-weight
// numbers; the article doesn't print new ones here.
//
// Run it:
//
//	go run ./build-your-own/part4
package main

import "fmt"

// THE WORKER (Structure)
type Neuron struct {
	Weight float64
}

// THE PREDICTION (Forward Pass)
func (n *Neuron) Predict(input float64) float64 {
	return input * n.Weight
}

// THE PERFORMANCE REVIEW (Backpropagation)
func (n *Neuron) Train(input, target, learningRate float64) {
	prediction := n.Predict(input)

	// The "Blame" (Gradient): How far off were we?
	gradient := 2 * (prediction - target) * input

	// The "Adjustment": Moving the weight to avoid future memos
	n.Weight -= learningRate * gradient
}

// THE MIDDLE MANAGERS (A floor of Workers with one boss-shaped hole:
// they never see the raw input's source and never speak to the user.)
type Layer struct {
	Workers []Neuron
}

func (l *Layer) Process(inputs []float64) []float64 {
	outputs := make([]float64, len(l.Workers))
	for i, worker := range l.Workers {
		rawVibe := inputs[0] * worker.Weight

		// THE RELU FILTER: "If it's not positive, don't report it."
		if rawVibe < 0 {
			outputs[i] = 0 // Silenced!
		} else {
			outputs[i] = rawVibe
		}
	}
	return outputs
}

func main() {
	// --- One Worker learns his one job ---
	// The boss hands him a 1.0; he should hand back a 1.0.
	worker := Neuron{Weight: 0.5}
	learningRate := 0.1

	fmt.Println("Training one Worker: give him 1.0, he should return 1.0")
	for epoch := 0; epoch < 100; epoch++ {
		if epoch%20 == 0 {
			fmt.Printf("Epoch %d: Worker returns %.4f (Target 1.0)\n", epoch, worker.Predict(1.0))
		}
		worker.Train(1.0, 1.0, learningRate)
	}
	fmt.Printf("After training: Worker returns %.4f — he learned the job.\n\n", worker.Predict(1.0))

	// --- A floor of Middle Managers ---
	// Three managers get the same report. The one whose
	// weight is negative has a "bad vibe" — the ReLU filter
	// silences him before the report can travel up.
	floor := Layer{Workers: []Neuron{
		{Weight: 0.5},
		{Weight: -0.5},
		{Weight: 0.25},
	}}

	fmt.Println("Three Middle Managers receive the number 1.0:")
	reports := floor.Process([]float64{1.0})
	for i, report := range reports {
		if report == 0 {
			fmt.Printf("  Manager %d: silenced by the filter (negative vibe)\n", i+1)
		} else {
			fmt.Printf("  Manager %d: reports %.2f up the ladder\n", i+1, report)
		}
	}
}
