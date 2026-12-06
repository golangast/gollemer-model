// The encoder reads, the decoder writes.
//
// This is the whole model, small enough to hold: a seq2seq.
// One stack of layers — the encoder — reads a line of numbers
// and squeezes it into a summary. A second stack — the decoder
// — writes a new line, one word at a time, starting from that
// summary and glancing back at the input as it goes.
//
// It is trained the same way as every rung before it: guess,
// blame, nudge, repeat. The only new thing is who does the
// nudging — an optimizer, which is just the nudge with a good
// memory for how each weight has been behaving. Three question
// and answer pairs are all it gets. Watch the loss fall, then
// watch it answer.
//
// Run it:
//
//	go run ./examples/04_encoder_decoder
package main

import (
	"fmt"
	"strings"

	"github.com/golangast/gollemer-model/nn"
	"github.com/golangast/gollemer-model/seq2seq"
	"github.com/golangast/gollemer-model/tokenizer"
	"github.com/golangast/gollemer-model/vocab"
)

func main() {
	// Three pairs. This is the model's whole education.
	pairs := [][2]string{
		{"how are you", "i am fine"},
		{"what is your name", "my name is gollemer"},
		{"good morning friend", "morning to you"},
	}

	// One word list for both sides — questions and answers draw
	// from the same small world.
	v := vocab.NewVocabulary()
	for _, p := range pairs {
		for _, line := range p {
			for _, word := range strings.Fields(line) {
				v.AddToken(word)
			}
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

	// Training rows. The question is just its word numbers,
	// padded with 0s so every row is the same length. The
	// answer wears the start marker at the front and the end
	// marker at the back — the start tells the decoder "begin",
	// the end teaches it when to stop.
	var inputs, targets [][]int
	maxIn, maxOut := 0, 0
	for _, p := range pairs {
		in, err := tok.Encode(p[0])
		if err != nil {
			panic(err)
		}
		out, err := tok.Encode(p[1])
		if err != nil {
			panic(err)
		}
		out = append([]int{v.BosID}, out...)
		out = append(out, v.EosID)
		inputs = append(inputs, in)
		targets = append(targets, out)
		if len(in) > maxIn {
			maxIn = len(in)
		}
		if len(out) > maxOut {
			maxOut = len(out)
		}
	}
	pad := func(rows [][]int, n int) {
		for i := range rows {
			for len(rows[i]) < n {
				rows[i] = append(rows[i], v.PaddingTokenID)
			}
		}
	}
	pad(inputs, maxIn)
	pad(targets, maxOut)

	// The optimizer: the nudge, with a memory.
	opt := nn.NewOptimizer(model.Parameters(), 0.01, 5)

	// One pair at a time: guess this pair, take the blame for
	// this pair, nudge. Three small lessons per epoch, repeated —
	// a tiny model memorizes faster this way than from one big
	// averaged lesson.
	const epochs = 500
	for epoch := 1; epoch <= epochs; epoch++ {
		var total float32
		for i := range inputs {
			opt.ZeroGrad()
			loss, err := seq2seq.TrainBatch(model, inputs[i:i+1], targets[i:i+1], v.PaddingTokenID)
			if err != nil {
				panic(err)
			}
			opt.Step()
			total += loss
		}
		if epoch == 1 || epoch%100 == 0 {
			fmt.Printf("epoch %3d  loss %.4f\n", epoch, total/float32(len(inputs)))
		}
	}

	// The exam: the same four questions. Everything it answers,
	// it answers from the nudges — there is no lookup table in
	// the model, no rule that says hello means hi there.
	fmt.Println()
	for _, p := range pairs {
		answer, err := model.Predict(p[0], 12)
		if err != nil {
			panic(err)
		}
		fmt.Printf("Q: %-20s A: %s\n", p[0], answer)
	}
}
