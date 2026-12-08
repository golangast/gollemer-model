package seq2seq

import (
	"encoding/gob"
	"fmt"
	"log"
	"os"

	"github.com/golangast/gollemer-model/tensor"
	"github.com/golangast/gollemer-model/tokenizer"
	"github.com/golangast/gollemer-model/vocab"
)

// The idea.
//
// This is the whole machine on one page. A Seq2Seq — a
// sequence-to-sequence model — takes a line of words and writes
// a different line of words back: a question in, an answer out.
// Two stacks of layers split the work. The encoder reads the
// input line and squeezes it into a summary. The decoder starts
// from that summary and writes the output line one word at a
// time. Neither stack ever sees a word: by the time a line
// reaches them it is a row of numbers, one number per word, and
// the line the decoder writes comes out as numbers too.
//
// The words used here, in plain terms:
//
//   - vocabulary — a word list with a number for each word.
//     This model keeps two sizes: the input vocabulary counts
//     the words the encoder may read, the output vocabulary
//     the words the decoder may write. They can be the same
//     list, but the code never assumes it.
//   - tokenizer — the translator between text and numbers. On
//     the way in it cuts a line of text into pieces and looks
//     up each piece's number; the output vocabulary turns the
//     decoder's numbers back into words on the way out. The
//     tokenizer is passed in, never saved — see Load.
//   - hidden state and cell state — the running summary. The
//     encoder's LSTM carries both from word to word as it
//     reads; whatever they hold after the last word is the
//     summary the decoder starts from.
//   - BOS and EOS — two special numbers in the output list:
//     BOS ("begin") sits at the front of every answer and
//     tells the decoder to start; EOS ("end") sits at the back
//     and teaches the decoder when to stop.
//   - teacher forcing — how Forward trains. At each step the
//     decoder is fed the real next word from the answer, not
//     its own guess, so every step practices "given the line
//     so far, what comes next?"
//
// A line's trip through Forward, in five steps:
//
//  1. Numbers in. The input line arrives as word numbers,
//     [batch, input length]; the answer arrives the same way,
//     wearing BOS at the front and EOS at the back.
//  2. The encoder reads. It returns two things: its per-word
//     states (kept aside for the decoder's glances back and
//     the copy mechanisms) and the final hidden and cell —
//     the summary.
//  3. The summary changes hands. The decoder's hidden and
//     cell start as exact copies of the encoder's final pair.
//  4. The decoder writes, one step per answer word. Step t is
//     fed answer word t (teacher forcing) and scores every
//     output word as the guess for word t+1. Each step's
//     hidden and cell carry into the next step.
//  5. The steps are stacked. The per-step scores are joined
//     into one box, [batch, answer length - 1, output vocab],
//     and returned for the loss to judge.
//
// The same trip at the smallest size that shows it: one line
// in, "how are you" (3 words), an answer of 3 words wearing
// BOS and EOS (5 numbers). Shapes only — H is the hidden size,
// V the output vocabulary size.
//
//	input numbers    [1, 3]      the line, one number per word
//	answer numbers   [1, 5]      BOS + 3 words + EOS
//	encoder states   [1, 3, H]   step 2: one state per word
//	summary          [1, H]      step 2: hidden, and cell alike
//	step scores      [1, 1, V]   step 4: one box per step
//	all scores       [1, 4, V]   step 5: 4 steps, stacked
//
// When the model answers for real there is no answer to feed
// it, so prediction (predict.go) feeds the decoder its own
// previous pick instead, starting from BOS, until it picks
// EOS or runs out of room. Forward above is the training
// version of the same loop.
//
// Saving and loading: Save copies the live model into its
// twin, SerializableSeq2Seq — same encoder, decoder, output
// vocabulary, hidden size and exact-match map, and nothing
// else — and writes the twin to a file with gob. Load reads
// the twin back and rebuilds a Seq2Seq around it, taking the
// tokenizer from the caller, because the tokenizer is not
// part of what is saved.

// SerializableSeq2Seq is a struct for saving and loading the model.
type SerializableSeq2Seq struct {
	Encoder     *Encoder
	Decoder     *Decoder
	OutputVocab *vocab.Vocabulary
	HiddenDim   int
	ExactMap    map[string]string
}

// Seq2Seq is the complete Encoder-Decoder model.
type Seq2Seq struct {
	Encoder     *Encoder
	Decoder     *Decoder
	Tokenizer   *tokenizer.Tokenizer // For encoding/decoding text
	OutputVocab *vocab.Vocabulary    // Vocabulary for the output descriptions
	HiddenDim   int
	ExactMap    map[string]string
	// BeamWidth > 1 makes PredictWithTrace decode by beam search
	// (cumulative log-probability, no length normalization) instead of
	// greedy argmax. Zero keeps the greedy loop. Only the chat's
	// social model opts in; every other domain, and training/eval,
	// keeps greedy. Not serialized: a freshly loaded model stays
	// greedy until a caller opts in.
	BeamWidth int
}

// NewSeq2Seq creates a new Seq2Seq model.
func NewSeq2Seq(inputVocabSize, outputVocabSize, embeddingDim, hiddenDim int, tok *tokenizer.Tokenizer, outVocab *vocab.Vocabulary) (*Seq2Seq, error) {
	encoder, err := NewEncoder(inputVocabSize, embeddingDim, hiddenDim)
	if err != nil {
		return nil, err
	}
	decoder, err := NewDecoder(outputVocabSize, embeddingDim, hiddenDim)
	if err != nil {
		return nil, err
	}
	return &Seq2Seq{
		Encoder:     encoder,
		Decoder:     decoder,
		Tokenizer:   tok,
		OutputVocab: outVocab,
		HiddenDim:   hiddenDim,
		ExactMap:    make(map[string]string),
	}, nil
}

func (m *Seq2Seq) SetExactMap(mappings map[string]string) {
	if m == nil {
		return
	}
	if mappings == nil {
		m.ExactMap = make(map[string]string)
		return
	}
	m.ExactMap = mappings
}

// Parameters returns all learnable parameters of the Seq2Seq model.
func (m *Seq2Seq) Parameters() []*tensor.Tensor {
	params := []*tensor.Tensor{}
	params = append(params, m.Encoder.Parameters()...)
	params = append(params, m.Decoder.Parameters()...)
	return params
}

// Forward performs a forward pass through the Seq2Seq model for training.
// It takes input sequence IDs and target output sequence IDs.
func (m *Seq2Seq) Forward(inputIDs, targetIDs *tensor.Tensor) (*tensor.Tensor, error) {
	// inputIDs: [batch_size, input_seq_len]
	// targetIDs: [batch_size, target_seq_len] (includes BOS and EOS)
	// Teacher forcing should predict the next token at each step, not the current token.
	// We feed targetIDs[:, t] and train against targetIDs[:, t+1], so the model learns
	// to map the prefix to the next token. This is the standard seq2seq objective.

	batchSize := inputIDs.Shape[0]
	targetSeqLen := targetIDs.Shape[1]
	if targetSeqLen <= 1 {
		return nil, fmt.Errorf("seq2seq target sequence must have at least 2 tokens (BOS + EOS)")
	}
	outputVocabSize := m.OutputVocab.Size()

	// Step 2: the encoder reads the input line.
	encoderOutputs, encoderHidden, encoderCell, err := m.Encoder.ForwardWithOutputs(inputIDs)
	if err != nil {
		return nil, fmt.Errorf("seq2seq encoder forward failed: %w", err)
	}

	stepOutputs := make([]*tensor.Tensor, 0, targetSeqLen-1)
	// Step 3: the summary changes hands to the decoder.
	decoderHidden := encoderHidden
	decoderCell := encoderCell

	// Copy history: per batch row, the decoder's own past LSTM states and
	// the token ids that produced them. Only used when the decoder carries
	// a copy gate.
	useCopy := m.Decoder.Copy != nil
	histStates := make([][][]float32, batchSize)
	histTokens := make([][]int, batchSize)

	// Encoder input token ids per batch row, for the encoder-side copy
	// gate. Extracted once from the input tensor.
	var encInputIDs [][]int
	if m.Decoder.EncoderCopy != nil {
		encLen := inputIDs.Shape[1]
		encInputIDs = make([][]int, batchSize)
		for b := 0; b < batchSize; b++ {
			encInputIDs[b] = make([]int, encLen)
			for t := 0; t < encLen; t++ {
				encInputIDs[b][t] = int(inputIDs.Data[b*encLen+t])
			}
		}
	}

	// Step 4: the decoder writes, one step per answer word.
	for t := 0; t < targetSeqLen-1; t++ {
		decoderInputData := make([]float32, batchSize)
		for b := 0; b < batchSize; b++ {
			decoderInputData[b] = targetIDs.Data[b*targetSeqLen+t]
		}
		decoderInput := tensor.NewTensor([]int{batchSize, 1}, decoderInputData, true)

		prediction, hidden, cell, err := m.Decoder.ForwardCopy(decoderInput, decoderHidden, decoderCell, histStates, histTokens, encoderOutputs, encInputIDs)
		if err != nil {
			return nil, fmt.Errorf("seq2seq decoder forward failed at step %d: %w", t, err)
		}

		reshapedPrediction, err := prediction.Reshape([]int{batchSize, 1, outputVocabSize})
		if err != nil {
			return nil, fmt.Errorf("seq2seq decoder reshape at step %d failed: %w", t, err)
		}
		stepOutputs = append(stepOutputs, reshapedPrediction)

		if useCopy {
			hiddenDim := hidden.Shape[1]
			for b := 0; b < batchSize; b++ {
				hOff := b * hiddenDim
				hs := append([]float32(nil), hidden.Data[hOff:hOff+hiddenDim]...)
				histStates[b] = append(histStates[b], hs)
				histTokens[b] = append(histTokens[b], int(decoderInputData[b]))
			}
		}

		decoderHidden = hidden
		decoderCell = cell
	}

	// Step 5: stack the steps into one box of scores.
	decoderOutputs, err := tensor.Concat(stepOutputs, 1)
	if err != nil {
		return nil, fmt.Errorf("seq2seq decoder output concat failed: %w", err)
	}
	return decoderOutputs, nil
}

// Save saves the Seq2Seq model to a file.
func (m *Seq2Seq) Save(filePath string) error {
	file, err := os.Create(filePath)
	if err != nil {
		return fmt.Errorf("failed to create file for saving model: %w", err)
	}
	defer file.Close()

	encoder := gob.NewEncoder(file)

	// Create a serializable version of the model
	serializableModel := &SerializableSeq2Seq{
		Encoder:     m.Encoder,
		Decoder:     m.Decoder,
		OutputVocab: m.OutputVocab,
		HiddenDim:   m.HiddenDim,
		ExactMap:    m.ExactMap,
	}

	if err := encoder.Encode(serializableModel); err != nil {
		return fmt.Errorf("failed to encode model: %w", err)
	}

	log.Printf("Seq2Seq model saved to %s", filePath)
	return nil
}

// Load loads the Seq2Seq model from a file.
func Load(filePath string, tok *tokenizer.Tokenizer) (*Seq2Seq, error) {
	file, err := os.Open(filePath)
	if err != nil {
		return nil, fmt.Errorf("failed to open file for loading model: %w", err)
	}
	defer file.Close()

	decoder := gob.NewDecoder(file)

	var serializableModel SerializableSeq2Seq
	if err := decoder.Decode(&serializableModel); err != nil {
		return nil, fmt.Errorf("failed to decode model: %w", err)
	}

	// Create a new Seq2Seq model from the loaded data
	model := &Seq2Seq{
		Encoder:     serializableModel.Encoder,
		Decoder:     serializableModel.Decoder,
		Tokenizer:   tok, // Tokenizer is not saved, it's passed in
		OutputVocab: serializableModel.OutputVocab,
		HiddenDim:   serializableModel.HiddenDim,
		ExactMap:    serializableModel.ExactMap,
	}

	log.Printf("Seq2Seq model loaded from %s", filePath)
	return model, nil
}
