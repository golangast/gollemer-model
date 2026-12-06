// A layer learns.
//
// Rung 01 was one weight, nudged by hand. A layer is that same
// idea as a reusable part: a box of weights and a box of biases
// with a forward pass — guess in, guess out — and the blame
// flows through it on its way down, the way a memo passes
// through a manager to the workers.
//
// Here one Linear layer learns the rule y = 2x + 3 from four
// examples. Nobody tells it the rule. It sees inputs and right
// answers, and the nudges do the rest — the same guess, blame,
// nudge as rung 01, except the "weight" is now a whole layer's
// worth, and there could be fifty layers stacked where this
// one sits.
//
// Run it:
//
//	go run ./examples/02_a_layer_learns
package main

import (
	"fmt"

	"github.com/golangast/gollemer-model/nn"
	"github.com/golangast/gollemer-model/tensor"
)

func main() {
	// The training examples: x down one side, the right answer
	// down the other. The rule behind them (y = 2x + 3) is
	// never stated anywhere in this program.
	inputs := tensor.NewTensor([]int{4, 1}, []float32{-1, 0, 1, 2}, false)
	answers := tensor.NewTensor([]int{4, 1}, []float32{1, 3, 5, 7}, false)

	// One layer: 1 number in, 1 number out. It starts with
	// small random weights — a new hire guessing.
	layer, err := nn.NewLinear(1, 1)
	if err != nil {
		panic(err)
	}

	const learningRate = 0.05

	for epoch := 1; epoch <= 200; epoch++ {
		// 1. Forward — the layer guesses all four answers.
		guess, err := layer.Forward(inputs)
		if err != nil {
			panic(err)
		}

		// 2. Loss — how wrong, as one number: the average
		//    squared gap between guess and answer.
		gap, err := guess.Add(must(answers.MulScalar(-1)))
		if err != nil {
			panic(err)
		}
		squared, err := gap.Mul(gap)
		if err != nil {
			panic(err)
		}
		loss, err := squared.Mean(0)
		if err != nil {
			panic(err)
		}

		// 3. Backward — the blame travels through the layer
		//    and lands on its weights and biases.
		for _, p := range layer.Parameters() {
			p.ZeroGrad()
		}
		if err := loss.Backward(tensor.NewTensor([]int{1}, []float32{1}, false)); err != nil {
			panic(err)
		}

		if epoch == 1 || epoch%50 == 0 {
			fmt.Printf("epoch %3d  loss %8.4f  weight %6.3f  bias %6.3f\n",
				epoch, loss.Data[0], layer.Weights.Data[0], layer.Biases.Data[0])
		}

		// 4. The nudge — every parameter in the layer moves a
		//    little against its blame.
		for _, p := range layer.Parameters() {
			for i := range p.Data {
				p.Data[i] -= learningRate * p.Grad.Data[i]
			}
		}
	}

	fmt.Printf("\nlearned: weight %.3f, bias %.3f — the rule was y = 2x + 3\n",
		layer.Weights.Data[0], layer.Biases.Data[0])
}

func must(t *tensor.Tensor, err error) *tensor.Tensor {
	if err != nil {
		panic(err)
	}
	return t
}
