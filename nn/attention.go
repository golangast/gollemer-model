package nn

import (
	"errors"
	"fmt"
	"math"

	. "github.com/golangast/gollemer-model/tensor"
)

// The idea.
//
// A word on its own does not say much. In "the dog chased the
// cat", what "chased" means depends on the dog and the cat
// around it. Attention is how a word finds that out: every word
// looks at every other word and decides how much to listen to
// each one. The listening is a set of shares — this word takes
// 50% of its meaning from that one, 30% from another — and the
// shares are learned, not written down anywhere. Training nudges
// the layer toward listening that makes the guesses better.
//
// The words used here, in plain terms:
//
//   - query — the question a word asks: "who here matters
//     to me?" Every word makes one from its own numbers.
//   - key — the label a word wears: "this is what I am about."
//     A question is compared against every label.
//   - value — the content a word shares: what it actually
//     hands over once someone listens to it.
//   - head — one listener. A head is a small attention run over
//     a slice of the numbers, free to care about one kind of
//     thing — one head might track who did the action, another
//     what it was done to. The layer runs several heads side by
//     side and mixes their answers.
//   - mask — a list of pairs that may not listen: a word being
//     written may not peek at words that come after it. Masked
//     scores are pushed far down before the shares are made, so
//     their share comes out as nothing.
//
// Forward is eight steps:
//
//  1. Make three copies of the input: a question, a label and
//     the content for every word (the Q, K and V projections).
//  2. Split each copy into heads: every head gets a slice of
//     every word's numbers.
//  3. Score the matches: every question against every label.
//     One grid of scores per head — a row per word, a score
//     for every word it could listen to.
//  4. Shrink the scores, so big numbers cannot shout down
//     the rest.
//  5. Apply the mask, for the pairs that may not listen.
//  6. Turn each row of scores into shares that add up to 1.
//     These are the attention weights: who listens to whom,
//     and by how much.
//  7. Mix the content: every word takes the blend of all the
//     words' content, weighted by its shares.
//  8. Join the heads back into one row per word and run one
//     last projection. That is the layer's answer.
//
// The same thing at the smallest size that shows it: 3 words,
// 4 numbers per word, 2 heads — so each head works with 2
// numbers per word. Shapes only; rung 05 of the examples
// (examples/05_attention_looks) runs exactly this and prints
// the shares it makes.
//
//	input            [1, 3, 4]   3 words, 4 numbers each
//	questions,       [1, 3, 4]   step 1: three copies
//	labels, content
//	... per head     [1, 2, 3, 2] step 2: 2 heads, 2 numbers each
//	scores           [1, 2, 3, 3] step 3: each word vs each word
//	shares           [1, 2, 3, 3] step 6: every row adds up to 1
//	blended content  [1, 2, 3, 2] step 7: still per head
//	output           [1, 3, 4]   step 8: heads joined, projected
//
// Two layers share the one implementation in this file.
// MultiHeadAttention is self-attention: one input plays all
// three parts — it is its own questions, labels and content.
// MultiHeadCrossAttention takes the questions from one line of
// words and the labels and content from another. Each public
// layer is a thin wrapper: it hands the shared core its
// projections and its inputs, and the core runs the eight
// steps. The two wrappers differ only where their Backward
// passes genuinely differ, and the core's fields below say
// where.

// attentionCore is the one implementation of the eight steps,
// shared by MultiHeadAttention and MultiHeadCrossAttention.
// A wrapper builds a core from its own fields before each
// Forward or Backward and copies the saved state back after;
// the core itself is per-call scratch.
type attentionCore struct {
	numQHeads  int
	numKVHeads int
	dimModel   int
	qHeadDim   int // Head dimension for queries; keys and values use kvHeadDim
	kvHeadDim  int // Head dimension for keys and values
	depth      int // The wrappers' Depth field, used by backward's reshapes

	name string // "multihead attention" or "cross-attention", for error messages
	mid  string // "" or "cross-attention ", inside error messages
	tag  string // "MHA" or "MHCA", prefixing Backward errors

	// cross is true for the cross-attention wrapper. The two
	// Backwards differ in three genuine ways, all switched by
	// this flag: cross-attention stores the Q/K/V and weights
	// gradients unconditionally (self-attention only when they
	// require grad), cross-attention reads the softmax gradient
	// back from the weights' Grad (where its reward hook adds
	// to it), and cross-attention validates the incoming
	// gradient's length.
	cross bool
	// checkNaN is true for the self-attention wrapper, whose
	// Forward rejects NaN or Inf scores.
	checkNaN bool
	// weightsReward is cross-attention's extra gradient added
	// to the attention weights in Backward; nil otherwise.
	weightsReward *Tensor
	// afterProjection, when set, runs right after each
	// projection's Backward in backward's step 6, with 0, 1, 2
	// for query, key, value. Cross-attention uses it to hand
	// each input gradient onward in the original order.
	afterProjection func(proj int)

	queryLinear  *Linear
	keyLinear    *Linear
	valueLinear  *Linear
	outputLinear *Linear

	// Saved by forward for backward.
	q, k, v                     *Tensor // Q, K, V after projection and head split
	attentionScores             *Tensor // Q·Kᵀ
	attentionWeights            *Tensor // Softmax(attentionScores) + mask
	attentionOutputBeforeConcat *Tensor // attentionWeights·V, before the heads are concatenated
	attentionOutput             *Tensor // The layer's final output
}

func (c *attentionCore) parameters() []*Tensor {
	params := c.queryLinear.Parameters()
	params = append(params, c.keyLinear.Parameters()...)
	params = append(params, c.valueLinear.Parameters()...)
	params = append(params, c.outputLinear.Parameters()...)
	return params
}

func (c *attentionCore) toGPU() {
	if c.queryLinear != nil {
		c.queryLinear.ToGPU()
	}
	if c.keyLinear != nil {
		c.keyLinear.ToGPU()
	}
	if c.valueLinear != nil {
		c.valueLinear.ToGPU()
	}
	if c.outputLinear != nil {
		c.outputLinear.ToGPU()
	}
}

func (c *attentionCore) clearLinears() {
	if c.queryLinear != nil {
		c.queryLinear.ClearState()
	}
	if c.keyLinear != nil {
		c.keyLinear.ClearState()
	}
	if c.valueLinear != nil {
		c.valueLinear.ClearState()
	}
	if c.outputLinear != nil {
		c.outputLinear.ClearState()
	}
}

func (c *attentionCore) setMode(training bool) {
	if c.queryLinear != nil {
		c.queryLinear.SetMode(training)
	}
	if c.keyLinear != nil {
		c.keyLinear.SetMode(training)
	}
	if c.valueLinear != nil {
		c.valueLinear.SetMode(training)
	}
	if c.outputLinear != nil {
		c.outputLinear.SetMode(training)
	}
}

// forward runs the eight steps from the top of this file over
// query, key and value, with an optional mask. The wrappers
// set the output's Creator: the graph knows the public layer,
// not this core.
func (c *attentionCore) forward(query, key, value, mask *Tensor) (*Tensor, error) {
	batchSize := query.Shape[0]
	qSeqLength := query.Shape[1]
	kvSeqLength := key.Shape[1] // Key and value share a sequence length.

	// Step 1 — make the three copies: every word writes a
	// question, a label and its content (Q, K and V).
	q, err := c.queryLinear.Forward(query)
	if err != nil {
		return nil, fmt.Errorf("%s query linear failed: %w", c.name, err)
	}
	k, err := c.keyLinear.Forward(key)
	if err != nil {
		return nil, fmt.Errorf("%s key linear failed: %w", c.name, err)
	}
	v, err := c.valueLinear.Forward(value)
	if err != nil {
		return nil, fmt.Errorf("%s value linear failed: %w", c.name, err)
	}

	// Step 2 — split each copy into heads:
	// [batch, seq, dim] -> [batch, heads, seq, headDim].
	qReshaped, err := q.Reshape([]int{batchSize, qSeqLength, c.numQHeads, c.qHeadDim})
	if err != nil {
		return nil, fmt.Errorf("failed to reshape %squery tensor: %w", c.mid, err)
	}

	qTransposed, err := qReshaped.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose %squery tensor: %w", c.mid, err)
	}
	c.q = qTransposed

	kReshaped, err := k.Reshape([]int{batchSize, kvSeqLength, c.numKVHeads, c.kvHeadDim})
	if err != nil {
		return nil, fmt.Errorf("failed to reshape %skey tensor: %w", c.mid, err)
	}
	kTransposed, err := kReshaped.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose %skey tensor: %w", c.mid, err)
	}
	c.k = kTransposed

	vReshaped, err := v.Reshape([]int{batchSize, kvSeqLength, c.numKVHeads, c.kvHeadDim})
	if err != nil {
		return nil, fmt.Errorf("failed to reshape %svalue tensor: %w", c.mid, err)
	}
	vTransposed, err := vReshaped.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose %svalue tensor: %w", c.mid, err)
	}
	c.v = vTransposed

	// Step 3 — score the matches: Q·Kᵀ, with Kᵀ of shape
	// [batch, heads, headDim, kvSeq]. The multiply needs one
	// K head per Q head, so unequal head counts are refused
	// rather than broadcast.
	kT_Transposed, err := kTransposed.Transpose(len(kTransposed.Shape)-2, len(kTransposed.Shape)-1)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose key tensor for %smultiplication: %w", c.mid, err)
	}

	if c.numQHeads != c.numKVHeads {
		return nil, errors.New("cross-attention simplified model requires NumQHeads == NumKVHeads")
	}

	attentionScores, err := qTransposed.MatMul(kT_Transposed)
	if err != nil {
		return nil, fmt.Errorf("failed to calculate %sattention scores (Q@K^T): %w", c.mid, err)
	}
	if c.checkNaN {
		for i, val := range attentionScores.Data {
			if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
				return nil, fmt.Errorf("attentionScores contains NaN or Inf at index %d", i)
			}
		}
	}
	c.attentionScores = attentionScores

	// Step 4 — shrink the scores by 1/sqrt(headDim), so big
	// numbers cannot shout down the rest.
	scale := float32(1.0 / math.Sqrt(float64(c.qHeadDim)))
	scaledAttentionScores, err := attentionScores.MulScalar(scale)
	if err != nil {
		return nil, fmt.Errorf("failed to scale %sattention scores: %w", c.mid, err)
	}
	if c.checkNaN {
		for i, val := range scaledAttentionScores.Data {
			if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
				return nil, fmt.Errorf("scaledAttentionScores contains NaN or Inf at index %d", i)
			}
		}
	}

	// Step 5 — apply the mask, if any: masked positions carry
	// large negative values, so the softmax below gives them
	// no weight. The common padding-mask shape [batch, 1, 1,
	// kvSeq] is broadcast by hand; anything else goes through
	// AddWithBroadcast.
	if mask != nil {
		if len(mask.Shape) == 4 && mask.Shape[1] == 1 && mask.Shape[2] == 1 && mask.Shape[0] == scaledAttentionScores.Shape[0] && mask.Shape[3] == scaledAttentionScores.Shape[3] {
			resultData := make([]float32, len(scaledAttentionScores.Data))
			kvSeq := scaledAttentionScores.Shape[3]
			qSeq := scaledAttentionScores.Shape[2]
			heads := scaledAttentionScores.Shape[1]
			batchSize := scaledAttentionScores.Shape[0]

			for b := 0; b < batchSize; b++ {
				mOffset := b * kvSeq
				for h := 0; h < heads; h++ {
					for q := 0; q < qSeq; q++ {
						offset := ((b*heads+h)*qSeq + q) * kvSeq
						for k := 0; k < kvSeq; k++ {
							resultData[offset+k] = scaledAttentionScores.Data[offset+k] + mask.Data[mOffset+k]
						}
					}
				}
			}
			maskedScores := NewTensor(scaledAttentionScores.Shape, resultData, scaledAttentionScores.RequiresGrad || mask.RequiresGrad)
			if maskedScores.RequiresGrad {
				maskedScores.Creator = &AddWithBroadcastOperation{A: scaledAttentionScores, B: mask}
			}
			scaledAttentionScores = maskedScores
		} else {
			maskedAttentionScores, err := scaledAttentionScores.AddWithBroadcast(mask)
			if err != nil {
				return nil, fmt.Errorf("failed to apply mask to %sattention scores: %w", c.mid, err)
			}
			scaledAttentionScores = maskedAttentionScores
		}
	}

	// Step 6 — softmax along the last dimension turns each
	// row of scores into shares that add up to 1: the
	// attention weights.
	attentionWeights, err := scaledAttentionScores.Softmax(len(scaledAttentionScores.Shape) - 1)
	if err != nil {
		return nil, fmt.Errorf("failed to apply softmax to attention scores: %w", err)
	}
	c.attentionWeights = attentionWeights

	// Step 7 — mix the content: every word takes the blend of
	// all words' values, weighted by its shares (weights·V).
	contextLayer, err := attentionWeights.MatMul(vTransposed)
	if err != nil {
		return nil, fmt.Errorf("failed to calculate context layer (Attention@V): %w", err)
	}

	c.attentionOutputBeforeConcat = contextLayer

	// Step 8 — join the heads back to [batch, qSeq, DimModel]
	// and run the output projection.
	contextLayerTransposed, err := contextLayer.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose context layer: %w", err)
	}

	outputShape := []int{batchSize, qSeqLength, c.dimModel}
	contextLayerReshaped, err := contextLayerTransposed.Reshape(outputShape)
	if err != nil {
		return nil, fmt.Errorf("failed to reshape %scontext layer: %w", c.mid, err)
	}

	output, err := c.outputLinear.Forward(contextLayerReshaped)
	if err != nil {
		return nil, fmt.Errorf("%s output linear failed: %w", c.name, err)
	}

	output.RequiresGrad = query.RequiresGrad || key.RequiresGrad || value.RequiresGrad ||
		c.queryLinear.Weights.RequiresGrad || (c.queryLinear.Biases != nil && c.queryLinear.Biases.RequiresGrad) ||
		c.keyLinear.Weights.RequiresGrad || (c.keyLinear.Biases != nil && c.keyLinear.Biases.RequiresGrad) ||
		c.valueLinear.Weights.RequiresGrad || (c.valueLinear.Biases != nil && c.valueLinear.Biases.RequiresGrad) ||
		c.outputLinear.Weights.RequiresGrad || (c.outputLinear.Biases != nil && c.outputLinear.Biases.RequiresGrad)

	c.attentionOutput = output

	return output, nil
}

// broadcastFlat spreads a flat [batch, dim] tensor over the
// sequence (and heads) of a gradient with shape [batch, N, N]
// or [batch, heads, N, N], so the shapes line up for the score
// multiply in backward's step 5. Anything else is returned
// unchanged.
func broadcastFlat(x *Tensor, gradShape []int) *Tensor {
	if (len(gradShape) != 3 && len(gradShape) != 4) || len(x.Shape) != 2 {
		return x
	}
	b := gradShape[0]
	var seq int
	if len(gradShape) == 3 {
		seq = gradShape[2]
	} else {
		seq = gradShape[3]
	}
	dim := x.Shape[1]

	if seq <= 1 {
		return x
	}

	newData := make([]float32, b*seq*dim)
	for i := 0; i < b; i++ {
		srcStart := i * dim
		if srcStart+dim > len(x.Data) {
			continue
		}
		src := x.Data[srcStart : srcStart+dim] // [dim]
		for s := 0; s < seq; s++ {
			dstStart := (i*seq + s) * dim
			copy(newData[dstStart:dstStart+dim], src)
		}
	}

	if len(gradShape) == 4 {
		// Broadcast over heads: [b, h, seq, dim]
		h := gradShape[1]
		fullData := make([]float32, b*h*seq*dim)
		chunkSize := seq * dim
		for i := 0; i < b; i++ {
			srcChunk := newData[i*chunkSize : (i+1)*chunkSize]
			for j := 0; j < h; j++ {
				dstStart := (i*h + j) * chunkSize
				copy(fullData[dstStart:dstStart+chunkSize], srcChunk)
			}
		}
		return NewTensor([]int{b, h, seq, dim}, fullData, x.RequiresGrad)
	}
	return NewTensor([]int{b, seq, dim}, newData, x.RequiresGrad)
}

// backward propagates grad — the gradient w.r.t. the layer's
// output, after the final linear — back through the output
// projection, the value multiply, the softmax, the score
// scaling and the Q·Kᵀ multiply, in that order.
//
// Read it as forward walked backwards: blame leaves by the
// door it came in. The numbered sections undo the steps from
// the top of this file in reverse — the output projection
// (step 8), the mixing (7), the softmax (6), the shrinking
// (4) and the scoring (3), then the splitting and the three
// copies (2 and 1). Step 5, the mask, needs no undoing: the
// mask is not learned, so blame passes through it untouched.
func (c *attentionCore) backward(grad *Tensor) error {
	if grad == nil || grad.Data == nil {
		return nil
	}

	if c.attentionOutput == nil {
		return errors.New("mha.attentionOutput is nil in backward pass")
	}
	if c.attentionOutput.Grad == nil {
		c.attentionOutput.Grad = NewTensor(grad.Shape, make([]float32, len(grad.Data)), false)
	}
	if c.cross && len(c.attentionOutput.Grad.Data) != len(grad.Data) {
		return fmt.Errorf("MHCA backward: gradient data length mismatch: expected %d, got %d", len(c.attentionOutput.Grad.Data), len(grad.Data))
	}
	safeAccumulate(c.attentionOutput.Grad.Data, grad.Data)

	if c.outputLinear != nil {
		err := c.outputLinear.Backward(c.attentionOutput.Grad)
		if err != nil {
			return err
		}
	}

	batchSize := c.attentionOutput.Grad.Shape[0]
	querySeqLen := c.attentionOutput.Grad.Shape[1]
	outDim := c.attentionOutput.Grad.Shape[2]
	numQHeads := c.numQHeads
	depth := c.depth

	// 1. Undo step 8, the output projection. Gradient w.r.t.
	//    its input:
	//    grad·Weightsᵀ, reshaped [b, s, out] -> [b, s, heads, depth]
	//    -> [b, heads, s, depth].
	weightsT, wtErr := c.outputLinear.Weights.Transpose(0, 1)
	if wtErr != nil {
		return fmt.Errorf("%s backward: transpose output weights failed: %w", c.tag, wtErr)
	}
	batchSeq := batchSize * querySeqLen
	gradFlat := NewTensor([]int{batchSeq, outDim}, c.attentionOutput.Grad.Data, false)
	gradContextFlat, matErr := gradFlat.MatMul(weightsT)
	if matErr != nil {
		return fmt.Errorf("%s backward: grad @ OutputWeights^T failed: %w", c.tag, matErr)
	}
	gradContext3D := NewTensor([]int{batchSize, querySeqLen, outDim}, gradContextFlat.Data, false)
	gradReshaped, reshErr := gradContext3D.Reshape([]int{batchSize, querySeqLen, numQHeads, depth})
	if reshErr != nil {
		return fmt.Errorf("%s backward: reshape grad failed: %w", c.tag, reshErr)
	}
	gradBeforeConcat, transpErr := gradReshaped.Transpose(1, 2)
	if transpErr != nil {
		return fmt.Errorf("%s backward: transpose grad failed: %w", c.tag, transpErr)
	}

	// 2. Undo step 7, the mixing: through the
	//    attentionWeights·V multiply.
	vTransposed, _ := c.v.Transpose(2, 3)
	gradAttentionWeights, _ := gradBeforeConcat.MatMul(vTransposed)
	if len(gradAttentionWeights.Data) != len(c.attentionWeights.Data) {
		return fmt.Errorf("%s backward: gradAttentionWeights size mismatch: %d vs %d", c.tag, len(gradAttentionWeights.Data), len(c.attentionWeights.Data))
	}

	// Where the softmax gradient is read from in section 3.
	// Cross-attention reads it back from the weights' Grad —
	// stored unconditionally, with the reward added — while
	// self-attention uses the local gradient directly and only
	// records it on the weights when they require grad.
	gradWeightsData := gradAttentionWeights.Data
	if c.cross {
		if c.attentionWeights.Grad == nil {
			c.attentionWeights.Grad = NewTensor(c.attentionWeights.Shape, make([]float32, len(c.attentionWeights.Data)), false)
		}
		safeAccumulate(c.attentionWeights.Grad.Data, gradAttentionWeights.Data)
		if c.weightsReward != nil && len(c.weightsReward.Data) == len(c.attentionWeights.Grad.Data) {
			safeAccumulate(c.attentionWeights.Grad.Data, c.weightsReward.Data)
		}
		gradWeightsData = c.attentionWeights.Grad.Data
	} else if c.attentionWeights.RequiresGrad {
		if c.attentionWeights.Grad == nil {
			c.attentionWeights.Grad = NewTensor(c.attentionWeights.Shape, make([]float32, len(c.attentionWeights.Data)), false)
		}
		safeAccumulate(c.attentionWeights.Grad.Data, gradAttentionWeights.Data)
	}

	attentionWeightsTransposed, _ := c.attentionWeights.Transpose(2, 3)
	gradV_per_head, _ := attentionWeightsTransposed.MatMul(gradBeforeConcat)

	if c.cross || c.v.RequiresGrad {
		if c.v.Grad == nil {
			c.v.Grad = NewTensor(c.v.Shape, make([]float32, len(c.v.Data)), false)
		}
		safeAccumulate(c.v.Grad.Data, gradV_per_head.Data)
	}

	// 3. Undo step 6, the softmax: dL/dS[i] = P[i]·(dL/dP[i] −
	// dot(dL/dP, P)), one row at a time.
	var gradAttentionScores *Tensor
	{
		attScoresShape := c.attentionWeights.Shape // [b, h, q_seq, kv_seq]
		b0 := attScoresShape[0]
		h0 := attScoresShape[1]
		s0 := attScoresShape[2]
		s1 := attScoresShape[3]
		gradScoresData := make([]float32, len(c.attentionWeights.Data))
		for b := range b0 {
			for h := range h0 {
				for i := range s0 {
					base := (b*h0*s0 + h*s0 + i) * s1
					p := c.attentionWeights.Data[base : base+s1]
					dp := gradWeightsData[base : base+s1]
					out := gradScoresData[base : base+s1]
					SoftmaxBackwardRow(p, dp, out)
				}
			}
		}
		gradAttentionScores = NewTensor(attScoresShape, gradScoresData, false)
	}

	// 4. Undo step 4, the shrinking: through the
	//    1/sqrt(headDim) scaling. (Self-attention scales by
	//    its HeadDim, cross-attention by its Depth; the
	//    constructors set them equal.)
	scaleDim := c.qHeadDim
	if c.cross {
		scaleDim = c.depth
	}
	scale := float32(1.0 / math.Sqrt(float64(scaleDim)))
	scaledGradScoresData := make([]float32, len(gradAttentionScores.Data))
	MulScalar(gradAttentionScores.Data, scale, scaledGradScoresData)
	gradAttentionScores = NewTensor(gradAttentionScores.Shape, scaledGradScoresData, false)

	// 5. Undo step 3, the scoring: through the Q·Kᵀ multiply.
	// When K was stored flat —
	// [batch, dim] against a [batch, N, N] or [batch, 1, N, N]
	// score gradient — broadcast it over the sequence (and
	// heads) first so the shapes line up.
	kForMatMul := broadcastFlat(c.k, gradAttentionScores.Shape)
	gradQ_per_head, err := gradAttentionScores.MatMul(kForMatMul)
	if err != nil {
		return fmt.Errorf("%s backward: gradQ MatMul failed: %w", c.tag, err)
	}
	if c.cross || c.q.RequiresGrad {
		if c.q.Grad == nil {
			c.q.Grad = NewTensor(c.q.Shape, make([]float32, len(c.q.Data)), false)
		}
		safeAccumulate(c.q.Grad.Data, gradQ_per_head.Data)
	}

	gradScoresTransposed, _ := gradAttentionScores.Transpose(2, 3)

	// The same broadcast for Q, against the transposed gradient.
	qForMatMul := broadcastFlat(c.q, gradScoresTransposed.Shape)
	gradK_per_head, err := gradScoresTransposed.MatMul(qForMatMul)
	if err != nil {
		return fmt.Errorf("%s backward: gradK MatMul failed: %w", c.tag, err)
	}
	if c.cross || c.k.RequiresGrad {
		if c.k.Grad == nil {
			c.k.Grad = NewTensor(c.k.Shape, make([]float32, len(c.k.Data)), false)
		}
		safeAccumulate(c.k.Grad.Data, gradK_per_head.Data)
	}

	// 6. Undo steps 2 and 1: merge the per-head gradients
	// ([b, h, s, d] -> [b, s, dim]) and hand them to the
	// projection layers, which blame the inputs from there.
	if c.q.Grad != nil {
		qGradTransposed, _ := c.q.Grad.Transpose(1, 2)
		gradQCombined, _ := qGradTransposed.Reshape([]int{batchSize, querySeqLen, outDim})
		if err = c.queryLinear.Backward(gradQCombined); err != nil {
			return err
		}
		if c.afterProjection != nil {
			c.afterProjection(0)
		}
	}

	if c.k.Grad != nil {
		kvSeqLen := c.k.Shape[2]
		kGradTransposed, _ := c.k.Grad.Transpose(1, 2)
		gradKCombined, _ := kGradTransposed.Reshape([]int{batchSize, kvSeqLen, outDim})
		if err = c.keyLinear.Backward(gradKCombined); err != nil {
			return err
		}
		if c.afterProjection != nil {
			c.afterProjection(1)
		}
	}

	if c.v.Grad != nil {
		vSeqLen := c.v.Shape[2]
		vGradTransposed, _ := c.v.Grad.Transpose(1, 2)
		gradVCombined, _ := vGradTransposed.Reshape([]int{batchSize, vSeqLen, outDim})
		if err = c.valueLinear.Backward(gradVCombined); err != nil {
			return err
		}
		if c.afterProjection != nil {
			c.afterProjection(2)
		}
	}

	return nil
}

// MultiHeadAttention is a multi-head self-attention layer:
// the input serves as query, key and value alike. The eight
// steps live in attentionCore, at the top of this file; this
// type is the wrapper that hands the core one input in all
// three roles.
type MultiHeadAttention struct {
	NumHeads        int
	DimModel        int
	HeadDim         int // DimModel / NumHeads
	Depth           int
	attentionOutput *Tensor
	// Saved by Forward for Backward.
	inputTensor                 *Tensor // The original input
	q, k, v                     *Tensor // Q, K, V after linear projection and splitting heads
	attentionScores             *Tensor // Q @ K^T
	attentionWeights            *Tensor // Softmax(attentionScores) + Mask
	attentionOutputBeforeConcat *Tensor // attentionWeights @ V (before concatenating heads)
	QueryLinear                 *Linear
	KeyLinear                   *Linear
	ValueLinear                 *Linear
	OutputLinear                *Linear
}

// NewMultiHeadAttention creates a MultiHeadAttention with all
// four projections at dimModel×dimModel. numKVHeads is
// accepted but not used separately: keys and values get as
// many heads as queries.
func NewMultiHeadAttention(dimModel, numHeads, numKVHeads int) (*MultiHeadAttention, error) {
	if dimModel%numHeads != 0 {
		return nil, fmt.Errorf("dimModel (%d) must be divisible by numHeads (%d)", dimModel, numHeads)
	}
	headDim := dimModel / numHeads

	queryLinear, err := NewLinear(dimModel, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create query linear layer: %w", err)
	}
	keyLinear, err := NewLinear(dimModel, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create key linear layer: %w", err)
	}
	valueLinear, err := NewLinear(dimModel, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create value linear layer: %w", err)
	}
	outputLinear, err := NewLinear(dimModel, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create output linear layer: %w", err)
	}

	return &MultiHeadAttention{
		NumHeads:     numHeads,
		DimModel:     dimModel,
		HeadDim:      headDim,
		Depth:        headDim,
		QueryLinear:  queryLinear,
		KeyLinear:    keyLinear,
		ValueLinear:  valueLinear,
		OutputLinear: outputLinear,
	}, nil
}

// core builds the shared implementation from this layer's
// fields, carrying the state Forward saved for Backward.
func (mha *MultiHeadAttention) core() *attentionCore {
	return &attentionCore{
		numQHeads:  mha.NumHeads,
		numKVHeads: mha.NumHeads,
		dimModel:   mha.DimModel,
		qHeadDim:   mha.HeadDim,
		kvHeadDim:  mha.HeadDim,
		depth:      mha.Depth,
		name:       "multihead attention",
		tag:        "MHA",
		checkNaN:   true,

		queryLinear:  mha.QueryLinear,
		keyLinear:    mha.KeyLinear,
		valueLinear:  mha.ValueLinear,
		outputLinear: mha.OutputLinear,

		q:                           mha.q,
		k:                           mha.k,
		v:                           mha.v,
		attentionScores:             mha.attentionScores,
		attentionWeights:            mha.attentionWeights,
		attentionOutputBeforeConcat: mha.attentionOutputBeforeConcat,
		attentionOutput:             mha.attentionOutput,
	}
}

// saveState copies the core's saved state back into the layer
// after a Forward.
func (mha *MultiHeadAttention) saveState(c *attentionCore) {
	mha.q = c.q
	mha.k = c.k
	mha.v = c.v
	mha.attentionScores = c.attentionScores
	mha.attentionWeights = c.attentionWeights
	mha.attentionOutputBeforeConcat = c.attentionOutputBeforeConcat
	mha.attentionOutput = c.attentionOutput
}

// Parameters returns all learnable parameters of the layer.
func (mha *MultiHeadAttention) Parameters() []*Tensor {
	return mha.core().parameters()
}

// ToGPU moves the layer's parameters to the GPU.
func (mha *MultiHeadAttention) ToGPU() {
	mha.core().toGPU()
}

// ClearState clears the intermediate states to free memory.
func (mha *MultiHeadAttention) ClearState() {
	if mha.attentionOutput != nil {
		mha.attentionOutput.Release()
	}
	if mha.inputTensor != nil {
		mha.inputTensor.Release()
	}
	if mha.q != nil {
		mha.q.Release()
	}
	if mha.k != nil {
		mha.k.Release()
	}
	if mha.v != nil {
		mha.v.Release()
	}
	if mha.attentionScores != nil {
		mha.attentionScores.Release()
	}
	if mha.attentionWeights != nil {
		mha.attentionWeights.Release()
	}
	if mha.attentionOutputBeforeConcat != nil {
		mha.attentionOutputBeforeConcat.Release()
	}

	mha.attentionOutput = nil
	mha.inputTensor = nil
	mha.q = nil
	mha.k = nil
	mha.v = nil
	mha.attentionScores = nil
	mha.attentionWeights = nil
	mha.attentionOutputBeforeConcat = nil

	mha.core().clearLinears()
}

// Backward propagates grad back through the layer; the shared
// core does the work (see its comment for the walkthrough).
func (mha *MultiHeadAttention) Backward(grad *Tensor) error {
	return mha.core().backward(grad)
}

// Forward runs self-attention over a single input of shape
// [batch, seqLength, DimModel]: the input is query, key and
// value at once, and its Mask, if set, is added to the scores
// before the softmax. The eight steps are the ones told at
// the top of this file. The intermediates are saved for
// Backward.
func (mha *MultiHeadAttention) Forward(inputs ...*Tensor) (*Tensor, error) {
	if len(inputs) != 1 {
		return nil, fmt.Errorf("MultiHeadAttention.Forward expects 1 input, got %d", len(inputs))
	}
	value := inputs[0]

	mha.inputTensor = value

	core := mha.core()
	output, err := core.forward(value, value, value, value.Mask)
	mha.saveState(core)
	if err != nil {
		return nil, err
	}
	if output.RequiresGrad {
		output.Creator = mha
	}
	return output, nil
}

// GetAttentionWeights returns the shares the last Forward
// made — step 6's weights, [batch, heads, seq, seq] — or nil
// before the first Forward. The cross-attention layer has
// the same getter; this one was missing, and without it the
// listening is invisible from outside the package.
func (mha *MultiHeadAttention) GetAttentionWeights() *Tensor {
	return mha.attentionWeights
}

// Inputs returns the stored input tensor, or nothing.
func (mha *MultiHeadAttention) Inputs() []*Tensor {
	if mha.inputTensor != nil {
		return []*Tensor{mha.inputTensor}
	}
	return []*Tensor{}
}

// SetMode sets the attention layer to training or inference mode.
func (mha *MultiHeadAttention) SetMode(training bool) {
	mha.core().setMode(training)
}

// MultiHeadCrossAttention is a multi-head cross-attention
// layer: queries come from the decoder, keys and values from
// the encoder output. The eight steps live in attentionCore,
// at the top of this file; this type is the wrapper that
// hands the core its three separate inputs.
type MultiHeadCrossAttention struct {
	NumQHeads  int
	NumKVHeads int
	DimModel   int
	DimKVHeads int // Head dimension for keys and values
	Depth      int // Head dimension for queries

	// An extra gradient added to the attention weights in
	// Backward, rewarding target–query grammatical alignment.
	AttentionWeightsReward *Tensor

	// Saved by Forward for Backward.
	queryTensor                 *Tensor // Query input, from the decoder
	keyTensor                   *Tensor // Key input, from the encoder
	valueTensor                 *Tensor // Value input, from the encoder
	q, k, v                     *Tensor // Q, K, V after projection and head split
	attentionScores             *Tensor // Q·Kᵀ
	attentionWeights            *Tensor // Softmax(attentionScores) + mask
	attentionOutputBeforeConcat *Tensor // attentionWeights·V, before the heads are concatenated
	attentionOutput             *Tensor // The layer's final output
	QueryLinear                 *Linear
	KeyLinear                   *Linear
	ValueLinear                 *Linear
	OutputLinear                *Linear
}

func (m *MultiHeadCrossAttention) Query() *Tensor { return m.queryTensor }
func (m *MultiHeadCrossAttention) Key() *Tensor   { return m.keyTensor }
func (m *MultiHeadCrossAttention) Value() *Tensor { return m.valueTensor }

func (m *MultiHeadCrossAttention) GetAttentionWeights() *Tensor {
	return m.attentionWeights
}

func (m *MultiHeadCrossAttention) SetInput(q *Tensor) {
	m.queryTensor = q
}

// NewMultiHeadCrossAttention creates a MultiHeadCrossAttention
// whose projections map queryDim (queries, and the output) and
// kvDim (keys and values) through dimModel.
func NewMultiHeadCrossAttention(dimModel, queryDim, kvDim, numQHeads, numKVHeads int) (*MultiHeadCrossAttention, error) {
	if dimModel%numQHeads != 0 {
		return nil, fmt.Errorf("dimModel (%d) must be divisible by numQHeads (%d)", dimModel, numQHeads)
	}
	if dimModel%numKVHeads != 0 {
		return nil, fmt.Errorf("dimModel (%d) must be divisible by numKVHeads (%d)", dimModel, numKVHeads)
	}
	dimKVHeads := dimModel / numKVHeads

	queryLinear, err := NewLinear(queryDim, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create cross-attention query linear layer: %w", err)
	}
	keyLinear, err := NewLinear(kvDim, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create cross-attention key linear layer: %w", err)
	}
	valueLinear, err := NewLinear(kvDim, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create cross-attention value linear layer: %w", err)
	}
	outputLinear, err := NewLinear(dimModel, queryDim)
	if err != nil {
		return nil, fmt.Errorf("failed to create cross-attention output linear layer: %w", err)
	}

	return &MultiHeadCrossAttention{
		NumQHeads:    numQHeads,
		NumKVHeads:   numKVHeads,
		DimModel:     dimModel,
		DimKVHeads:   dimKVHeads,
		Depth:        dimModel / numQHeads,
		QueryLinear:  queryLinear,
		KeyLinear:    keyLinear,
		ValueLinear:  valueLinear,
		OutputLinear: outputLinear,
	}, nil
}

// core builds the shared implementation from this layer's
// fields, carrying the state Forward saved for Backward.
func (mha *MultiHeadCrossAttention) core() *attentionCore {
	return &attentionCore{
		numQHeads:  mha.NumQHeads,
		numKVHeads: mha.NumKVHeads,
		dimModel:   mha.DimModel,
		qHeadDim:   mha.DimModel / mha.NumQHeads,
		kvHeadDim:  mha.DimKVHeads,
		depth:      mha.Depth,
		name:       "cross-attention",
		mid:        "cross-attention ",
		tag:        "MHCA",
		cross:      true,

		weightsReward: mha.AttentionWeightsReward,

		queryLinear:  mha.QueryLinear,
		keyLinear:    mha.KeyLinear,
		valueLinear:  mha.ValueLinear,
		outputLinear: mha.OutputLinear,

		q:                           mha.q,
		k:                           mha.k,
		v:                           mha.v,
		attentionScores:             mha.attentionScores,
		attentionWeights:            mha.attentionWeights,
		attentionOutputBeforeConcat: mha.attentionOutputBeforeConcat,
		attentionOutput:             mha.attentionOutput,
	}
}

// saveState copies the core's saved state back into the layer
// after a Forward.
func (mha *MultiHeadCrossAttention) saveState(c *attentionCore) {
	mha.q = c.q
	mha.k = c.k
	mha.v = c.v
	mha.attentionScores = c.attentionScores
	mha.attentionWeights = c.attentionWeights
	mha.attentionOutputBeforeConcat = c.attentionOutputBeforeConcat
	mha.attentionOutput = c.attentionOutput
}

// Parameters returns all learnable parameters of the layer.
func (mha *MultiHeadCrossAttention) Parameters() []*Tensor {
	return mha.core().parameters()
}

// ToGPU moves the layer's parameters to the GPU.
func (mha *MultiHeadCrossAttention) ToGPU() {
	mha.core().toGPU()
}

// ClearState clears the intermediate states to free memory.
func (mha *MultiHeadCrossAttention) ClearState() {
	mha.attentionOutput = nil
	mha.queryTensor = nil
	mha.keyTensor = nil
	mha.valueTensor = nil
	mha.q = nil
	mha.k = nil
	mha.v = nil
	mha.attentionScores = nil
	mha.attentionWeights = nil
	mha.attentionOutputBeforeConcat = nil

	mha.core().clearLinears()
}

// Inputs returns the stored query, key and value tensors, or
// nothing. The mask is not included: it carries no gradient.
func (mha *MultiHeadCrossAttention) Inputs() []*Tensor {
	if mha.queryTensor != nil && mha.keyTensor != nil && mha.valueTensor != nil {
		return []*Tensor{mha.queryTensor, mha.keyTensor, mha.valueTensor}
	}
	return []*Tensor{}
}

// propagateInputGrad hands a projection's input gradient
// onward to the layer's input tensor, after the core's step 6
// ran that projection's Backward. When the projection's
// input IS this tensor — the usual case — Linear.Backward
// has already accumulated the gradient into input.Grad, and
// there is nothing to hand onward: adding it again would
// double every input gradient (the bug this fixes). The copy
// below only matters when the layer's recorded input is a
// different tensor than the one the projection saw.
func (mha *MultiHeadCrossAttention) propagateInputGrad(input *Tensor, lin *Linear) {
	if input == nil {
		return
	}
	if input.Grad == nil {
		input.Grad = NewTensor(input.Shape, make([]float32, len(input.Data)), false)
	}
	src := lin.Input()
	if src == nil || src.Grad == nil || src == input {
		return
	}
	if len(src.Grad.Data) == len(input.Grad.Data) {
		safeAccumulate(input.Grad.Data, src.Grad.Data)
	}
}

// Backward propagates grad back through the layer. The shared
// core does the eight-step walk; as each projection's
// Backward lands, its input gradient is handed onward —
// queries to the decoder state, keys and values to the
// encoder output — in the original order.
func (mha *MultiHeadCrossAttention) Backward(grad *Tensor) error {
	core := mha.core()
	core.afterProjection = func(proj int) {
		switch proj {
		case 0:
			mha.propagateInputGrad(mha.queryTensor, mha.QueryLinear)
		case 1:
			mha.propagateInputGrad(mha.keyTensor, mha.KeyLinear)
		case 2:
			mha.propagateInputGrad(mha.valueTensor, mha.ValueLinear)
		}
	}
	if err := core.backward(grad); err != nil {
		return err
	}

	if mha.AttentionWeightsReward != nil {
		mha.AttentionWeightsReward.Release()
		mha.AttentionWeightsReward = nil
	}
	return nil
}

// Forward runs cross-attention over three or four inputs:
// query (from the decoder, [batch, targetSeq, queryDim]), key
// and value (from the encoder output, [batch, sourceSeq,
// kvDim]), and an optional mask. The intermediates are saved
// for Backward.
func (mha *MultiHeadCrossAttention) Forward(inputs ...*Tensor) (*Tensor, error) {
	if len(inputs) < 3 || len(inputs) > 4 {
		return nil, fmt.Errorf("MultiHeadCrossAttention.Forward expects 3 or 4 inputs (query, key, value, optional mask), got %d", len(inputs))
	}

	query := inputs[0]
	key := inputs[1]
	value := inputs[2]
	var mask *Tensor
	if len(inputs) == 4 {
		mask = inputs[3]
	}

	// Save for Backward.
	mha.queryTensor = query
	mha.keyTensor = key
	mha.valueTensor = value

	core := mha.core()
	output, err := core.forward(query, key, value, mask)
	mha.saveState(core)
	if err != nil {
		return nil, err
	}
	if output.RequiresGrad {
		output.Creator = mha
	}
	return output, nil
}

// SetMode sets the cross-attention layer to training or inference mode.
func (mhca *MultiHeadCrossAttention) SetMode(training bool) {
	mhca.core().setMode(training)
}
