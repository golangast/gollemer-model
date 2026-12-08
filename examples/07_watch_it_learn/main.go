// Watch it learn.
//
// Every rung before this one showed learning already done, or
// showed the loss — a number — going down. A falling number is
// easy to shrug at. This rung asks the model the same question
// all the way through its education and prints what it
// actually says, so you can watch an answer form: first
// nothing, then a word or two it half-remembers, then the
// answer, whole.
//
// One question, one answer — that is the model's whole world.
// It is the seq2seq of rung 04 with a single lesson, asked out
// loud again and again while it learns.
//
// One honest shortcut: a new model's weights start out
// random, different every run. This rung pins them to a
// fixed pattern before training starts, so the education —
// and this output — is the same every time you run it.
//
// Run it:
//
//	go run ./examples/07_watch_it_learn
package main

import (
	"fmt"
	"math"
	"strings"

	"github.com/golangast/gollemer-model/nn"
	"github.com/golangast/gollemer-model/seq2seq"
	"github.com/golangast/gollemer-model/tokenizer"
	"github.com/golangast/gollemer-model/vocab"
)

func main() {
	// The whole curriculum: one question, one answer. The
	// words overlap — the, dog, is — so a half-learned answer
	// is still readable as half an answer.
	question := "where is the dog"
	answer := "the dog is outside"

	// One word list for both sides, as in rung 04.
	v := vocab.NewVocabulary()
	for _, line := range []string{question, answer} {
		for _, word := range strings.Fields(line) {
			v.AddToken(word)
		}
	}
	tok, err := tokenizer.NewTokenizer(v)
	if err != nil {
		panic(err)
	}

	// The model: words become vectors of 24 numbers, the
	// encoder and decoder think in 48.
	model, err := seq2seq.NewSeq2Seq(v.Size(), v.Size(), 24, 48, tok, v)
	if err != nil {
		panic(err)
	}

	// Pin the starting weights to a fixed pattern. The values
	// are arbitrary — a sine wave walked across every weight
	// in the model — what matters is only that they are the
	// same on every run, so the learning below is too.
	k := 0
	for _, param := range model.Parameters() {
		for i := range param.Data {
			param.Data[i] = float32(math.Sin(float64(k)*1.37)) * 0.4
			k++
		}
	}

	// The training row: the question as word numbers, the
	// answer wearing its start and end markers.
	in, err := tok.Encode(question)
	if err != nil {
		panic(err)
	}
	out, err := tok.Encode(answer)
	if err != nil {
		panic(err)
	}
	out = append([]int{v.BosID}, out...)
	out = append(out, v.EosID)
	inputs := [][]int{in}
	targets := [][]int{out}

	// The optimizer: the nudge, with a memory.
	opt := nn.NewOptimizer(model.Parameters(), 0.01, 5)

	says := func() string {
		said, err := model.Predict(question, 12)
		if err != nil {
			panic(err)
		}
		if said == "" {
			said = "(no words yet)"
		}
		return said
	}

	// Before any training: a new hire, guessing.
	fmt.Printf("before any lessons, it says: %s\n", says())

	// One lesson per epoch: guess this pair, take the blame
	// for this pair, nudge. Every five epochs at first, stop
	// and ask the question out loud.
	const epochs = 100
	for epoch := 1; epoch <= epochs; epoch++ {
		opt.ZeroGrad()
		loss, err := seq2seq.TrainBatch(model, inputs, targets, v.PaddingTokenID)
		if err != nil {
			panic(err)
		}
		opt.Step()
		if (epoch%5 == 0 && epoch <= 30) || epoch == epochs {
			fmt.Printf("epoch %4d  loss %8.4f  it says: %s\n", epoch, loss, says())
		}
	}

	fmt.Printf("\nthe answer it was taught: %s\n", answer)
}
