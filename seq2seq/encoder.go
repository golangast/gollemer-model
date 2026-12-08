package seq2seq

import (
	"fmt"

	"github.com/golangast/gollemer-model/nn"
	"github.com/golangast/gollemer-model/tensor"
)

// The idea.
//
// The encoder reads a line in. It is handed the line as word
// numbers — one number per word — and its whole job is to
// squeeze the line into a summary small enough to hand to the
// decoder. It does not answer anything and it does not decide
// anything. It reads, and what it remembers is the summary.
//
// The words used here, in plain terms:
//
//   - embedding — a lookup table with one row of numbers per
//     word. A word's number picks its row. The row is learned:
//     words the training treats alike end up with rows alike.
//   - LSTM — the reader. A layer with a memory: it takes one
//     word's row at a time and updates two running states as
//     it goes, so what it makes of a word depends on the words
//     before it.
//   - hidden state — the reader's running note: what the line
//     so far adds up to. It is rewritten at every word.
//   - cell state — the reader's longer memory, carried beside
//     the hidden state and updated more slowly. The pair of
//     them is the summary.
//
// Reading a line is four steps:
//
//  1. Look up every word's row. The line of numbers becomes a
//     line of rows, all looked up in one go.
//  2. Start blank: hidden and cell both begin as zeros.
//  3. Read one word at a time. Each step feeds one word's row
//     into the LSTM along with the running hidden and cell,
//     and takes back the updated pair.
//  4. The pair left after the last word is the summary.
//
// The same thing at the smallest size that shows it: one line
// of 3 words, 4 numbers per word's row, a hidden size of 5.
// Shapes only.
//
//	word numbers   [1, 3]      the line in
//	word rows      [1, 3, 4]   step 1: one row per word
//	one step in    [1, 4]      step 3: a single word's row
//	summary        [1, 5]      step 4: hidden, and cell alike
//
// Two doors out. Forward returns just the summary — the final
// hidden and cell — and that is where it goes next: model.go
// hands the pair straight to the decoder as its starting
// hidden and cell. ForwardWithOutputs runs the same four
// steps and also keeps every step's hidden state, one per
// word, in a [batch, length, hidden] box. Those per-word
// states are what the decoder's cross-attention glances back
// at, and what the copy mechanisms point into; a caller that
// only needs the summary uses Forward.

// Encoder is the encoder part of the Seq2Seq model.
type Encoder struct {
	Embedding *nn.Embedding
	LSTM      *nn.LSTM
}

// NewEncoder creates a new Encoder.
func NewEncoder(inputVocabSize, embeddingDim, hiddenDim int) (*Encoder, error) {
	lstm, err := nn.NewLSTM(embeddingDim, hiddenDim, 1)
	if err != nil {
		return nil, fmt.Errorf("failed to create LSTM for encoder: %w", err)
	}
	return &Encoder{
		Embedding: nn.NewEmbedding(inputVocabSize, embeddingDim),
		LSTM:      lstm,
	}, nil
}

// Forward performs a forward pass through the encoder.
func (e *Encoder) Forward(inputIDs *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	// inputIDs: [batch_size, sequence_length]
	// Step 1: look up every word's row.
	embedded, err := e.Embedding.Forward(inputIDs)
	if err != nil {
		return nil, nil, fmt.Errorf("encoder embedding forward failed: %w", err)
	}

	batchSize := inputIDs.Shape[0]
	seqLength := inputIDs.Shape[1]
	hiddenSize := e.LSTM.HiddenSize

	// Step 2: hidden and cell start blank.
	hidden := tensor.NewTensor([]int{batchSize, hiddenSize}, make([]float32, batchSize*hiddenSize), true)
	cell := tensor.NewTensor([]int{batchSize, hiddenSize}, make([]float32, batchSize*hiddenSize), true)

	// Step 3: read one word at a time.
	for t := range seqLength {
		// Get the input for the current time step
		timeStepInput, err := embedded.Slice(1, t, t+1)
		if err != nil {
			return nil, nil, err
		}
		timeStepInput, err = timeStepInput.Reshape([]int{batchSize, e.Embedding.DimModel})
		if err != nil {
			return nil, nil, err
		}

		hidden, cell, err = e.LSTM.Forward(timeStepInput, hidden, cell)
		if err != nil {
			return nil, nil, fmt.Errorf("encoder LSTM forward failed at step %d: %w", t, err)
		}
	}

	// Step 4: the last pair is the summary.
	return hidden, cell, nil
}

// ForwardWithOutputs performs a forward pass through the encoder, returning
// the per-timestep hidden states [B, seq_len, H] in addition to the final
// (hidden, cell). The per-timestep outputs are needed for cross-attention.
func (e *Encoder) ForwardWithOutputs(inputIDs *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, *tensor.Tensor, error) {
	// inputIDs: [batch_size, sequence_length]
	// Steps 1-3 are Forward's; this version also keeps each
	// step's hidden state on the way through.
	embedded, err := e.Embedding.Forward(inputIDs)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("encoder embedding forward failed: %w", err)
	}

	batchSize := inputIDs.Shape[0]
	seqLength := inputIDs.Shape[1]
	hiddenSize := e.LSTM.HiddenSize

	hidden := tensor.NewTensor([]int{batchSize, hiddenSize}, make([]float32, batchSize*hiddenSize), true)
	cell := tensor.NewTensor([]int{batchSize, hiddenSize}, make([]float32, batchSize*hiddenSize), true)

	// Collect per-timestep hidden states for cross-attention.
	outputs := tensor.NewTensor([]int{batchSize, seqLength, hiddenSize}, make([]float32, batchSize*seqLength*hiddenSize), false)

	for t := range seqLength {
		// Get the input for the current time step
		timeStepInput, err := embedded.Slice(1, t, t+1)
		if err != nil {
			return nil, nil, nil, err
		}
		timeStepInput, err = timeStepInput.Reshape([]int{batchSize, e.Embedding.DimModel})
		if err != nil {
			return nil, nil, nil, err
		}

		hidden, cell, err = e.LSTM.Forward(timeStepInput, hidden, cell)
		if err != nil {
			return nil, nil, nil, fmt.Errorf("encoder LSTM forward failed at step %d: %w", t, err)
		}

		// Copy hidden [B, H] into outputs [B, seq_len, H] at position t.
		for b := 0; b < batchSize; b++ {
			srcOff := b * hiddenSize
			dstOff := (b*seqLength + t) * hiddenSize
			copy(outputs.Data[dstOff:dstOff+hiddenSize], hidden.Data[srcOff:srcOff+hiddenSize])
		}
	}

	return outputs, hidden, cell, nil
}

// Parameters returns all learnable parameters of the Encoder.
func (e *Encoder) Parameters() []*tensor.Tensor {
	params := []*tensor.Tensor{}
	params = append(params, e.Embedding.Parameters()...)
	params = append(params, e.LSTM.Parameters()...)
	return params
}
