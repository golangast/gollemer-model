// Attention looks.
//
// Rung 04's decoder glanced back at the input as it wrote.
// This rung opens up that glance — one attention layer, on
// its own, so you can watch it happen.
//
// Three words go in, each one a row of 4 numbers. The layer
// runs 2 heads: each word asks its question, wears its label,
// and shares its content, and out come the shares — how much
// each word listens to each other word. That is step 6 of
// the story told at the top of nn/attention.go, printed.
//
// Two honest shortcuts. The words' numbers are made up,
// chosen so the pattern is easy to see; in a trained model
// they are learned from examples. And the layer's four
// projections start out random, so this rung pins them to
// the identity — each word's question, label and content are
// just its own numbers, unmixed. Nothing talks but the
// words themselves, and the output is the same every run.
//
// Run it:
//
//	go run ./examples/05_attention_looks
package main

import (
	"fmt"

	"github.com/golangast/gollemer-model/nn"
	"github.com/golangast/gollemer-model/tensor"
)

func main() {
	words := []string{"dog", "runs", "fast"}

	// One row of 4 numbers per word. Head 1 will work with
	// the first two numbers of each row, head 2 with the
	// last two — watch which halves resemble each other.
	vectors := []float32{
		2, 0, 1, 0, // dog
		2, 1, 0, 0, // runs
		0, 0, 1, 2, // fast
	}

	// The layer: 4 numbers per word, 2 heads.
	attn, err := nn.NewMultiHeadAttention(4, 2, 2)
	if err != nil {
		panic(err)
	}

	// Pin every projection to the identity and clear the
	// biases: out comes in, unchanged. A projection is a
	// [4, 4] box of weights; the identity has 1s down the
	// diagonal and 0s everywhere else.
	identity := func(l *nn.Linear) {
		for i := range l.Weights.Data {
			l.Weights.Data[i] = 0
		}
		for d := 0; d < 4; d++ {
			l.Weights.Data[d*4+d] = 1
		}
		for i := range l.Biases.Data {
			l.Biases.Data[i] = 0
		}
	}
	identity(attn.QueryLinear)
	identity(attn.KeyLinear)
	identity(attn.ValueLinear)
	identity(attn.OutputLinear)

	// One batch, three words, four numbers each: [1, 3, 4].
	input := tensor.NewTensor([]int{1, 3, 4}, vectors, false)
	if _, err := attn.Forward(input); err != nil {
		panic(err)
	}

	fmt.Println("Three words, four numbers each:")
	for i, w := range words {
		fmt.Printf("  %-5s %v\n", w, vectors[i*4:i*4+4])
	}

	// The shares: [1, 2, 3, 3] — per head, one row per
	// listening word, one share per word listened to. Every
	// row adds up to 1.
	weights := attn.GetAttentionWeights()
	halves := []string{"the first two numbers", "the last two numbers"}
	for head := 0; head < 2; head++ {
		fmt.Printf("\nHead %d, listening with %s:\n", head+1, halves[head])
		for i, w := range words {
			fmt.Printf("  %-5s listens to:", w)
			for j, other := range words {
				share := weights.Data[(head*3+i)*3+j]
				fmt.Printf("  %s %.2f", other, share)
			}
			fmt.Println()
		}
	}

	fmt.Println()
	fmt.Println("A word with nothing in a head's half of the numbers")
	fmt.Println("has no reason to prefer anyone, so it listens to all")
	fmt.Println("three evenly — look for the 0.33 rows. In a trained")
	fmt.Println("model the projections are learned, and the listening")
	fmt.Println("is learned with them. The eight steps behind these")
	fmt.Println("shares are told at the top of nn/attention.go.")
}
