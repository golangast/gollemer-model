// Step 0 — one number learns.
//
// This is the smallest neural network there is, and you are
// going to type it yourself: one input, one weight, one bias,
// one target. It makes a guess, finds out how wrong it was,
// works out the blame, and nudges the weight. Guess, blame,
// nudge — everything in the real engine is those three moves,
// at bigger sizes. Here they fit on one screen, in plain Go,
// with nothing imported but fmt.
//
// The numbers are the ones from the "Basic Neural Network"
// article: input 10, target 5, weight starts at 0.5, bias at
// 1.0. Rung 01 of the examples ladder runs this exact problem
// with the real tensor doing the blaming. Here you work the
// blame out by hand, the way the article does — that is the
// only difference, and doing it once by hand is how the
// trick stops being magic.
//
// Type it, then run it:
//
//	go run ./build-your-own/step00_one_number_learns
package main

import "fmt"

func main() {
	// The cast. Four plain numbers — no boxes yet; the box
	// arrives in step 1. The weight and the bias are the two
	// numbers allowed to learn.
	input := 10.0 // what we are given
	target := 5.0 // what we want the guess to become
	weight := 0.5 // the guess is input × weight + bias
	bias := 1.0

	// How big a nudge each unit of blame buys.
	//
	// Try breaking it: set this to 0.1 and run again. The
	// guess leaps clean over the target, lands further away
	// on the other side, and the loss explodes — a nudge too
	// big unmakes learning. Set it to 0.00001 instead, and
	// 60 rounds barely move the guess: too small fails too,
	// just quietly.
	const learningRate = 0.001

	for round := 1; round <= 60; round++ {
		// 1. Guess. One multiply, one add. Every guess this
		//    kind of machine ever makes is this line, run
		//    over whole boxes of numbers at once.
		guess := input*weight + bias

		// 2. How wrong? The gap between guess and target,
		//    squared, so a big miss counts far more than a
		//    small one. One number that says how bad things
		//    are: the loss.
		gap := guess - target
		loss := gap * gap

		// 3. Blame. Each learning number gets a share, in
		//    proportion to how much it caused the miss. The
		//    shares are slopes: how fast the loss grows if
		//    that number grows. The weight's slope carries
		//    the input with it — the bigger the input, the
		//    more a wrong weight hurts. Take the formulas
		//    on trust for now; in step 2 you teach a box to
		//    work them out by itself.
		blameWeight := 2 * gap * input
		blameBias := 2 * gap

		if round == 1 || round%15 == 0 {
			fmt.Printf("round %2d  guess %6.3f  loss %8.4f  blame: weight %7.3f, bias %6.3f\n",
				round, guess, loss, blameWeight, blameBias)
		}

		// 4. Nudge. Each number steps a little against its
		//    blame. This — repeated thousands of times, over
		//    millions of weights — is all that learning is.
		weight -= learningRate * blameWeight
		bias -= learningRate * blameBias
	}

	fmt.Printf("\nlearned: weight %.3f, bias %.3f — 10 × %.3f + %.3f = %.3f (target 5)\n",
		weight, bias, weight, bias, input*weight+bias)
}
