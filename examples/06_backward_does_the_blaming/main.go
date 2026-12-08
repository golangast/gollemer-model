// Backward does the blaming.
//
// Rung 01's chain had one road: the loss blamed the guess, the
// guess blamed the weight. Real models are not chains, they are
// webs — one weight feeds the guess by several roads at once.
// This rung builds the smallest web that shows it: one weight
// whose work reaches the guess by two roads, and a second
// weight standing on one of them.
//
// The weight w is blamed down both roads, and its two shares
// simply add up. That adding-up, over millions of roads, is
// all that Backward ever does — and it is idea 4 in the
// README, worked in numbers: call Backward once, and every
// weight in the building knows its share.
//
// Run it:
//
//	go run ./examples/06_backward_does_the_blaming
package main

import (
	"fmt"

	"github.com/golangast/gollemer-model/tensor"
)

func main() {
	// The cast. The input and the target are fixed. The two
	// weights, w and v, are the boxes allowed to learn.
	input := tensor.NewTensor([]int{1}, []float32{3}, false)
	target := tensor.NewTensor([]int{1}, []float32{12}, false)
	w := tensor.NewTensor([]int{1}, []float32{2}, true)
	v := tensor.NewTensor([]int{1}, []float32{0.5}, true)

	// How big a nudge each unit of blame buys.
	const learningRate = 0.001

	for epoch := 1; epoch <= 40; epoch++ {
		// 1. Forward — the guess, built as a web:
		//
		//        p = input * w          (w's work)
		//        q = p * v              (v builds on w's work)
		//        guess = p + q
		//
		//    w reaches the guess twice: once directly through
		//    p, and once again through q. Every operation
		//    remembers what it did and what it was fed.
		p, err := input.Mul(w)
		if err != nil {
			panic(err)
		}
		q, err := p.Mul(v)
		if err != nil {
			panic(err)
		}
		guess, err := p.Add(q)
		if err != nil {
			panic(err)
		}

		// 2. Loss — the reality check: the gap to the target,
		//    squared.
		gap, err := guess.Add(must(target.MulScalar(-1)))
		if err != nil {
			panic(err)
		}
		loss, err := gap.Mul(gap)
		if err != nil {
			panic(err)
		}

		// 3. Backward — the blame. One call, and it travels
		//    every road backwards. p is blamed twice — once
		//    by the guess directly, once through q — and the
		//    two shares land in the same box and add. Then p
		//    passes everything it collected on to w.
		w.ZeroGrad()
		v.ZeroGrad()
		if err := loss.Backward(tensor.NewTensor([]int{1}, []float32{1}, false)); err != nil {
			panic(err)
		}

		if epoch == 1 {
			// The blame, opened up. The guess's blame for p
			// is the whole of the guess's own blame; whatever
			// else p collected arrived by the road through q.
			direct := guess.Grad.Data[0] // blame that reached p directly
			viaQ := p.Grad.Data[0] - direct
			fmt.Printf("the web: p = 3 x w, q = p x v, guess = p + q\n")
			fmt.Printf("guess %.3f, target 12, loss %.3f\n\n", guess.Data[0], loss.Data[0])
			fmt.Printf("blame for w arrives by two roads:\n")
			fmt.Printf("  direct road (guess -> p -> w):      %7.3f x input 3 = %7.3f\n", direct, direct*3)
			fmt.Printf("  the long way (guess -> q -> p -> w): %6.3f x input 3 = %7.3f\n", viaQ, viaQ*3)
			fmt.Printf("  w's total share: %7.3f\n", w.Grad.Data[0])
			fmt.Printf("blame for v (one road only):           %7.3f\n\n", v.Grad.Data[0])
		}
		if epoch <= 6 || epoch%10 == 0 {
			fmt.Printf("epoch %3d  guess %7.3f  loss %9.4f\n", epoch, guess.Data[0], loss.Data[0])
		}

		// 4. The nudge. Each weight moves a little against
		//    its total blame — w against the sum of its two
		//    roads, never against either one alone.
		w.Data[0] -= learningRate * w.Grad.Data[0]
		v.Data[0] -= learningRate * v.Grad.Data[0]
	}

	fmt.Printf("\nlearned: w %.3f, v %.3f — guess %.3f against target 12\n",
		w.Data[0], v.Data[0], 3*w.Data[0]+3*w.Data[0]*v.Data[0])
}

func must(t *tensor.Tensor, err error) *tensor.Tensor {
	if err != nil {
		panic(err)
	}
	return t
}
