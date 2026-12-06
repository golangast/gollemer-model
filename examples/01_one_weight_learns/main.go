// One weight learns.
//
// This is the smallest neural network there is: one input, one
// weight, one bias, one target. It makes a guess, finds out how
// wrong it was, works out the blame, and nudges the weight.
// Guess, blame, nudge — everything in this repository is those
// three moves, at bigger sizes.
//
// The numbers are the ones from the "Basic Neural Network"
// article: input 10, target 5, weight starts at 0.5, bias at 1.0.
// In the article the blame is worked out by hand. Here the tensor
// works it out itself — that is the only difference, and it is
// the whole point of the tensor package.
//
// Run it:
//
//	go run ./examples/01_one_weight_learns
package main

import (
	"fmt"

	"github.com/golangast/gollemer-model/tensor"
)

func main() {
	// The cast. A tensor is a box of numbers; these boxes hold
	// one number each. The weight and the bias are the two boxes
	// allowed to learn, so they ask for gradients (true).
	input := tensor.NewTensor([]int{1}, []float32{10}, false)
	target := tensor.NewTensor([]int{1}, []float32{5}, false)
	weight := tensor.NewTensor([]int{1}, []float32{0.5}, true)
	bias := tensor.NewTensor([]int{1}, []float32{1.0}, true)

	// How big a nudge each unit of blame buys. Too big and the
	// guess jumps over the target forever; too small and
	// training takes all day.
	const learningRate = 0.001

	for epoch := 1; epoch <= 60; epoch++ {
		// 1. Forward — the guess.
		//    prediction = input * weight + bias
		guess, err := input.Mul(weight)
		if err != nil {
			panic(err)
		}
		if guess, err = guess.Add(bias); err != nil {
			panic(err)
		}

		// 2. Loss — the reality check. How wrong, as one number:
		//    the gap between guess and target, squared, so a
		//    big miss counts far more than a small one.
		gap, err := guess.Add(must(target.MulScalar(-1)))
		if err != nil {
			panic(err)
		}
		loss, err := gap.Mul(gap)
		if err != nil {
			panic(err)
		}

		// 3. Backward — the blame. Every operation remembers
		//    what it did, so the loss can hand blame back down
		//    the chain: the guess blames the weight and the
		//    bias, each in proportion to how much it caused.
		//    After this call, weight.Grad and bias.Grad hold
		//    their shares. Nobody works out a gradient by hand.
		weight.ZeroGrad()
		bias.ZeroGrad()
		if err := loss.Backward(tensor.NewTensor([]int{1}, []float32{1}, false)); err != nil {
			panic(err)
		}

		if epoch == 1 || epoch%15 == 0 {
			fmt.Printf("epoch %2d  guess %6.3f  loss %8.4f  blame: weight %7.3f, bias %6.3f\n",
				epoch, guess.Data[0], loss.Data[0], weight.Grad.Data[0], bias.Grad.Data[0])
		}

		// 4. The nudge. Each weight moves a little against its
		//    blame. This line — repeated at every size, over
		//    every weight — is all that learning is.
		weight.Data[0] -= learningRate * weight.Grad.Data[0]
		bias.Data[0] -= learningRate * bias.Grad.Data[0]
	}

	fmt.Printf("\nlearned: weight %.3f, bias %.3f — 10 × %.3f + %.3f = %.3f (target 5)\n",
		weight.Data[0], bias.Data[0], weight.Data[0], bias.Data[0],
		10*weight.Data[0]+bias.Data[0])
}

func must(t *tensor.Tensor, err error) *tensor.Tensor {
	if err != nil {
		panic(err)
	}
	return t
}
