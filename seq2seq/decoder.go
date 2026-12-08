package seq2seq

import (
	"fmt"

	"github.com/golangast/gollemer-model/nn"
	"github.com/golangast/gollemer-model/tensor"
)

// The idea.
//
// The decoder writes a line out, one word at a time. One call
// to Forward writes nothing by itself: it takes in a single
// word — the word just written, or the begin marker for the
// very first step — and answers with a score for every word
// that could come next. The caller picks a word from the
// scores, feeds that word back in, and calls again. The line
// is written by the loop around this file (model.go for
// training, predict.go for real answers); this file is the
// one step inside it.
//
// The words used here, in plain terms:
//
//   - hidden state and cell state — the decoder's own running
//     note and longer memory, the same pair the encoder uses.
//     Only the first step starts from the encoder's summary:
//     the pair handed in then is replaced, step by step, by
//     the decoder's own. The summary steers the start of the
//     line, not every word of it.
//   - logits — the scores. One per word in the output
//     vocabulary, bigger meaning "this word fits next, as far
//     as the model can tell." Picking the biggest is one way
//     to choose; the scores themselves are all this file
//     returns.
//   - cross-attention — a glance back. The decoder's current
//     state asks a question of the encoder's per-word states
//     and takes a blend of them as an answer, so a word being
//     written can lean on the input words it is about. (The
//     idea block in nn/attention.go covers how the glance
//     itself works.)
//   - mixture of experts (MoE) — a small panel of specialist
//     layers. A gate picks the few whose say counts for this
//     step, and their blended say refines the state before it
//     is scored. This decoder always runs it: 4 experts, the
//     top 2 per step.
//   - copy bias — an optional nudge to the scores toward words
//     seen somewhere verbatim — words the decoder has already
//     written (Copy), or words in the encoder's input
//     (EncoderCopy) — so names and paths can survive the trip
//     word for word instead of being re-guessed.
//
// One step, in six parts:
//
//  1. Look up the word it was fed: one row from the embedding
//     table, as in the encoder.
//  2. One LSTM step: the row, plus the hidden and cell handed
//     in, become a new hidden and cell.
//  3. The glance back — only if switched on. Plainly: the
//     decoder this constructor builds does NOT use
//     cross-attention. NewDecoder leaves CrossAttn nil, and a
//     nil CrossAttn (or no encoder states handed in) skips
//     this part entirely, exactly as the model ran before
//     cross-attention existed. A caller switches it on per
//     domain by setting the field. When it runs, what the
//     glance returns is ADDED to the LSTM's state, not put in
//     its place — the decoder keeps its own note and gains
//     the grounding on top.
//  4. The experts refine the state (the MoE above).
//  5. One linear layer turns the refined state into the
//     scores: one logit per output word.
//  6. The copy biases — only if set. Copy and EncoderCopy are
//     also nil unless a caller sets them, and with both nil
//     the scores from step 5 are returned untouched.
//
// The step returns the scores plus the new hidden and cell,
// which the caller hands straight back in with the next word.
//
// The same step at the smallest size that shows it: a batch
// of one, a hidden size of 5, an output vocabulary of V words.
// Shapes only.
//
//	word in         [1, 1]      the one word this step is fed
//	its row         [1, 4]      step 1, at 4 numbers per row
//	new hidden      [1, 5]      step 2: and cell alike
//	glance in/out   [1, 1, 5]   step 3: the state as one "word"
//	scores          [1, V]      step 5: one per writable word

// Decoder is the decoder part of the Seq2Seq model.
type Decoder struct {
	Embedding *nn.Embedding
	LSTM      *nn.LSTM
	MoE       *nn.MoE // mixture-of-experts refines the LSTM state before projection
	Output    *nn.Linear
	// CrossAttn is encoder-decoder cross-attention: the decoder attends to
	// the encoder's per-timestep outputs when generating each token. This
	// lets the model actually READ the input (e.g. code) instead of relying
	// solely on the compressed final encoder state. Nil disables it.
	CrossAttn *nn.MultiHeadCrossAttention
	// Copy is the pointer/copy mechanism over the decoder's own output
	// history. Nil disables it: decoding is then exactly the pre-copy
	// behavior, so old checkpoints stay valid.
	Copy *CopyGate
	// EncoderCopy is the pointer/copy mechanism over the encoder's input:
	// at each decode step it attends over the encoder's per-timestep
	// states and biases the logits toward the input tokens (file paths,
	// signatures, identifiers). This is what lets the model reproduce
	// input-specific tokens verbatim instead of retrieving memorized
	// answers. Nil disables it.
	EncoderCopy *CopyGate
	// PtrGen is the pointer-generator head over the encoder's input
	// positions (see copying_from_input.go). Set only for the speccopy domain;
	// nil elsewhere, and training and prediction then use the
	// baseline paths, so old checkpoints stay valid.
	PtrGen *PointerGen
}

// MoE configuration for the decoder.
const (
	decoderMoENumExperts = 4
	decoderMoETopK       = 2
)

// NewDecoder creates a new Decoder.
func NewDecoder(outputVocabSize, embeddingDim, hiddenDim int) (*Decoder, error) {
	outputLayer, err := nn.NewLinear(hiddenDim, outputVocabSize)
	if err != nil {
		return nil, fmt.Errorf("failed to create output linear layer for decoder: %w", err)
	}
	lstm, err := nn.NewLSTM(embeddingDim, hiddenDim, 1)
	if err != nil {
		return nil, fmt.Errorf("failed to create LSTM for decoder: %w", err)
	}
	moe, err := nn.NewMoE(hiddenDim, decoderMoENumExperts, decoderMoETopK, hiddenDim/2)
	if err != nil {
		return nil, fmt.Errorf("failed to create MoE layer for decoder: %w", err)
	}
	// CrossAttn is nil by default and enabled per domain by the
	// caller; nil means exactly the pre-attention behavior, so
	// other domains and their existing models are untouched.
	return &Decoder{
		Embedding: nn.NewEmbedding(outputVocabSize, embeddingDim),
		LSTM:      lstm,
		MoE:       moe,
		Output:    outputLayer,
		CrossAttn: nil,
	}, nil
}

// Forward performs a forward pass through the decoder.
// It takes the previous output token, and the encoder's final hidden and cell states.
func (d *Decoder) Forward(inputTokenID *tensor.Tensor, hidden, cell *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, *tensor.Tensor, error) {
	return d.ForwardCopy(inputTokenID, hidden, cell, nil, nil, nil, nil)
}

// ForwardCopy is Forward plus the copy mechanism. histStates[b] holds the
// decoder's own past LSTM states for batch row b and histTokens[b] the token
// ids that produced them; when d.Copy is nil (or history is empty) the copy
// bias is zero and this is exactly Forward.
// encOut (optional, may be nil) holds the encoder's per-timestep outputs
// [B, enc_len, H] for cross-attention; when nil (or d.CrossAttn is nil) the
// decoder runs exactly as before.
func (d *Decoder) ForwardCopy(inputTokenID *tensor.Tensor, hidden, cell *tensor.Tensor, histStates [][][]float32, histTokens [][]int, encOut *tensor.Tensor, encInputIDs [][]int) (*tensor.Tensor, *tensor.Tensor, *tensor.Tensor, error) {
	// inputTokenID: [batch_size, 1] (single token ID)
	// Step 1: look up the fed word's row.
	embedded, err := d.Embedding.Forward(inputTokenID)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("decoder embedding forward failed: %w", err)
	}
	// embedded: [batch_size, 1, embedding_dim]

	// Reshape embedded to [batch_size, embedding_dim]
	embeddedReshaped, err := embedded.Reshape([]int{embedded.Shape[0], embedded.Shape[2]})
	if err != nil {
		return nil, nil, nil, fmt.Errorf("decoder embedding reshape failed: %w", err)
	}

	// Step 2: one LSTM step.
	// LSTM expects input [batch_size, input_size]
	newHidden, newCell, err := d.LSTM.Forward(embeddedReshaped, hidden, cell)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("decoder LSTM forward failed: %w", err)
	}
	// newHidden, newCell: [batch_size, hidden_dim]

	// Step 3: the glance back, only when cross-attention is set.
	// Cross-attention (inference): let the decoder look at the encoder's
	// per-timestep outputs when generating this token. Query is the LSTM
	// state reshaped to [B, 1, H]; key/value is encOut [B, enc_len, H].
	// When CrossAttn or encOut is nil, this is skipped (exact old behavior).
	moeIn, err := newHidden.Reshape([]int{newHidden.Shape[0], 1, newHidden.Shape[1]})
	if err != nil {
		return nil, nil, nil, fmt.Errorf("decoder MoE input reshape failed: %w", err)
	}
	if d.CrossAttn != nil && encOut != nil {
		attnOut, err := d.CrossAttn.Forward(moeIn, encOut, encOut)
		if err != nil {
			return nil, nil, nil, fmt.Errorf("decoder cross-attention forward failed: %w", err)
		}
		// Residual: ADD the attended context to the LSTM state instead of
		// replacing it. The 1-head PoC replaced moeIn with attnOut, which
		// discarded the decoder's recurrent state whenever attention was
		// noisy — likely why it scored worse than the no-attention baseline.
		// Residual keeps the learned signal and adds grounding on top.
		moeIn, err = moeIn.Add(attnOut) // [B, 1, H]
		if err != nil {
			return nil, nil, nil, fmt.Errorf("decoder cross-attention residual add failed: %w", err)
		}
	}

	// Step 4: the experts refine the state.
	// Mixture-of-experts: route the (possibly attended) LSTM state through
	// the top-k experts before projecting to vocabulary logits.
	moeOut, _, err := d.MoE.Forward(moeIn)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("decoder MoE forward failed: %w", err)
	}
	moeOut2D, err := moeOut.Reshape([]int{moeOut.Shape[0], moeOut.Shape[2]})
	if err != nil {
		return nil, nil, nil, fmt.Errorf("decoder MoE output reshape failed: %w", err)
	}

	// Step 5: score every output word.
	// Apply linear layer to the MoE-refined state
	prediction, err := d.Output.Forward(moeOut2D)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("decoder output linear layer failed: %w", err)
	}
	// prediction: [batch_size, output_vocab_size] (logits for next token)

	// Step 6: the copy biases, only when set.
	// Copy mechanism: bias the logits toward tokens the decoder has
	// already emitted, so identifiers survive long-range dependencies.
	if d.Copy != nil && len(histStates) > 0 {
		batchSize := prediction.Shape[0]
		hiddenDim := moeOut2D.Shape[1]
		vocabSize := prediction.Shape[1]
		for b := 0; b < batchSize && b < len(histStates); b++ {
			var toks []int
			if b < len(histTokens) {
				toks = histTokens[b]
			}
			qOff := b * hiddenDim
			query := moeOut2D.Data[qOff : qOff+hiddenDim]
			lOff := b * vocabSize
			genLogits := prediction.Data[lOff : lOff+vocabSize]
			d.Copy.forwardCopyStep(query, genLogits, histStates[b], toks)
		}
	}

	// Encoder-side copy: bias the logits toward tokens in the ENCODER's
	// input (the code block), so file paths, signatures, and identifiers
	// can be reproduced verbatim instead of retrieved from memory.
	if d.EncoderCopy != nil && encOut != nil && len(encInputIDs) > 0 {
		batchSize := prediction.Shape[0]
		hiddenDim := moeOut2D.Shape[1]
		vocabSize := prediction.Shape[1]
		encLen := encOut.Shape[1]
		for b := 0; b < batchSize && b < len(encInputIDs); b++ {
			// Extract encoder states for batch row b: [enc_len, H]
			encStates := make([][]float32, encLen)
			for t := 0; t < encLen; t++ {
				off := (b*encLen + t) * hiddenDim
				encStates[t] = encOut.Data[off : off+hiddenDim]
			}
			qOff := b * hiddenDim
			query := moeOut2D.Data[qOff : qOff+hiddenDim]
			lOff := b * vocabSize
			genLogits := prediction.Data[lOff : lOff+vocabSize]
			d.EncoderCopy.forwardCopyStep(query, genLogits, encStates, encInputIDs[b])
		}
	}

	return prediction, newHidden, newCell, nil
}

// Parameters returns all learnable parameters of the Decoder.
func (d *Decoder) Parameters() []*tensor.Tensor {
	params := []*tensor.Tensor{}
	params = append(params, d.Embedding.Parameters()...)
	params = append(params, d.LSTM.Parameters()...)
	if d.MoE != nil {
		params = append(params, d.MoE.Parameters()...)
	}
	params = append(params, d.Output.Parameters()...)
	if d.CrossAttn != nil {
		params = append(params, d.CrossAttn.Parameters()...)
	}
	if d.Copy != nil {
		params = append(params, d.Copy.Parameters()...)
	}
	if d.EncoderCopy != nil {
		params = append(params, d.EncoderCopy.Parameters()...)
	}
	if d.PtrGen != nil {
		params = append(params, d.PtrGen.Parameters()...)
	}
	return params
}
