// Part 1 — the bouncer and his two scouts.
//
// This is the complete program from Part 1 of the
// "Basic Neural Network" series, with the same numbers and
// the same names the article gives them. Two scouts look at
// the input and form an opinion. The Final Bouncer listens
// to both, weighted by how much he trusts each one, and
// makes the guess. When the guess is wrong, the blame
// travels back down the chain of command — bouncer, then
// scouts — and everybody nudges.
//
// Run it:
//
//	go run ./build-your-own/part1
package main

import "fmt"

func main() {
	// --- 1. INITIALIZATION (Setting the Stage) ---

	// Scout A: Starts with a small positive bias
	w1_a, b1_a := 0.2, 0.0

	// Scout B: Starts with a negative weight (looking for "bad" things)
	w1_b, b1_b := -0.5, 0.0

	// Final Bouncer: These weights are the "Trust Level" for each scout.
	// w2_a is trust in Scout A, w2_b is trust in Scout B.
	w2_a, w2_b, b2 := 0.4, 0.8, 0.0

	// Training Variables
	learningRate := 0.01
	input := 10.0 // The data we are showing the network
	target := 5.0 // The "Perfect Answer" we want the network to eventually guess

	fmt.Println("Starting Training...")

	// --- 2. THE EPOCH LOOP (Practice makes perfect) ---
	for epoch := 0; epoch < 100; epoch++ {

		// --- FORWARD PASS (The Guess) ---

		// Step A: Scouts look at the input and form an opinion (Linear)
		hidden_pred_a := (input * w1_a) + b1_a
		hidden_pred_b := (input * w1_b) + b1_b

		// Step B: Scouts apply their "Logic Gate" (Non-linear)
		// This turns a simple math equation into a "Decision"
		hidden_out_a := ReLU(hidden_pred_a)
		hidden_out_b := ReLU(hidden_pred_b)

		// Step C: The CEO makes a prediction
		// The Final Bouncer listens to both scouts and makes a guess.
		// He multiplies their opinions by his "Trust" (w2) and adds his own bias (b2)
		prediction := (hidden_out_a * w2_a) + (hidden_out_b * w2_b) + b2

		// --- LOSS CALCULATION (The Reality Check) ---
		// How far was our guess from the target?
		// If prediction is 6 and target is 5, loss is 1.0 (Too high!)
		loss := prediction - target

		// The CEO finds out they are wrong of course. Time to pass it down.

		// --- BACKWARD PASS (The Blame Chain) ---

		// Step D: Blame the Final Bouncer's "Trust" (Layer 2)
		// "The guess was too high because I trusted Scout A's output too much."
		w2a_grad := loss * hidden_out_a
		w2b_grad := loss * hidden_out_b
		b2_grad := loss * 1.0 // Bias always takes a direct share of the blame

		// Step E: The Manager needs to send the message to the workers
		// Pass the blame BACK to the Scouts (The Chain Rule).
		// We calculate 'hidden_error'. This is the bouncer saying:
		// "Hey Scout A, I trusted you with a weight of w2_a, and we failed by 'loss'.
		// Also, did your ReLU gate let this error through?"
		error_a := (loss * w2_a) * ReLUDerivative(hidden_pred_a)
		w1a_grad := error_a * input // How much should Scout A change their weight?
		b1a_grad := error_a * 1.0

		error_b := (loss * w2_b) * ReLUDerivative(hidden_pred_b)
		w1b_grad := error_b * input
		b1b_grad := error_b * 1.0

		// --- THE UPDATE (The Nudge) ---
		// We subtract the gradient (blame) multiplied by learningRate.
		// If the blame was positive, the weight gets smaller.
		// If the blame was negative, the weight gets larger.
		w2_a -= learningRate * w2a_grad
		w2_b -= learningRate * w2b_grad
		b2 -= learningRate * b2_grad

		w1_a -= learningRate * w1a_grad
		b1_a -= learningRate * b1a_grad

		w1_b -= learningRate * w1b_grad
		b1_b -= learningRate * b1b_grad

		// Log progress every 10 steps
		if epoch%10 == 0 {
			fmt.Printf("Epoch %d: Bouncer guessed %.2f (Target 5.0). Error: %.2f\n", epoch, prediction, loss)
		}
	}

	fmt.Println("Training Complete!")
}

// ReLU (Rectified Linear Unit) is our "Logic Gate."
// If the score is negative, the scout says "I have nothing to report" (0).
// If the score is positive, the scout passes the information along.
func ReLU(x float64) float64 {
	if x < 0 {
		return 0
	}
	return x
}

// ReLUDerivative is used during the Backward Pass.
// It tells us: "If the gate was closed during the forward pass,
// no blame can be passed back through it."
func ReLUDerivative(x float64) float64 {
	if x <= 0 {
		return 0
	}
	return 1
}
