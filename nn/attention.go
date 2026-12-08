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
// In this file the input plays all three parts — it is its own
// questions, labels and content. That is self-attention. The
// sibling in cross_attention.go takes the questions from one
// line of words and the labels and content from another.
//
// MultiHeadAttention is a multi-head self-attention layer:
// the input serves as query, key and value alike.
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

// Parameters returns all learnable parameters of the layer.
func (mha *MultiHeadAttention) Parameters() []*Tensor {
	params := mha.QueryLinear.Parameters()
	params = append(params, mha.KeyLinear.Parameters()...)
	params = append(params, mha.ValueLinear.Parameters()...)
	params = append(params, mha.OutputLinear.Parameters()...)
	return params
}

// ToGPU moves the layer's parameters to the GPU.
func (mha *MultiHeadAttention) ToGPU() {
	if mha.QueryLinear != nil {
		mha.QueryLinear.ToGPU()
	}
	if mha.KeyLinear != nil {
		mha.KeyLinear.ToGPU()
	}
	if mha.ValueLinear != nil {
		mha.ValueLinear.ToGPU()
	}
	if mha.OutputLinear != nil {
		mha.OutputLinear.ToGPU()
	}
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

	if mha.QueryLinear != nil {
		mha.QueryLinear.ClearState()
	}
	if mha.KeyLinear != nil {
		mha.KeyLinear.ClearState()
	}
	if mha.ValueLinear != nil {
		mha.ValueLinear.ClearState()
	}
	if mha.OutputLinear != nil {
		mha.OutputLinear.ClearState()
	}
}

// Backward propagates grad — the gradient w.r.t. the layer's
// output, after the final linear — back through the output
// projection, the value multiply, the softmax, the score
// scaling and the Q·Kᵀ multiply, in that order.
//
// Read it as Forward walked backwards: blame leaves by the
// door it came in. The numbered sections undo the steps from
// the top of this file in reverse — the output projection
// (step 8), the mixing (7), the softmax (6), the shrinking
// (4) and the scoring (3), then the splitting and the three
// copies (2 and 1). Step 5, the mask, needs no undoing: the
// mask is not learned, so blame passes through it untouched.
func (mha *MultiHeadAttention) Backward(grad *Tensor) error {
	if grad == nil || grad.Data == nil {
		return nil
	}

	if mha.attentionOutput == nil {
		return errors.New("mha.attentionOutput is nil in backward pass")
	}
	if mha.attentionOutput.Grad == nil {
		mha.attentionOutput.Grad = NewTensor(grad.Shape, make([]float32, len(grad.Data)), false)
	}
	safeAccumulate(mha.attentionOutput.Grad.Data, grad.Data)

	if mha.OutputLinear != nil {
		err := mha.OutputLinear.Backward(mha.attentionOutput.Grad)
		if err != nil {
			return err
		}
	}

	batchSize := mha.attentionOutput.Grad.Shape[0]
	seqLength := mha.attentionOutput.Grad.Shape[1]
	dimModel := mha.attentionOutput.Grad.Shape[2]
	numHeads := mha.NumHeads
	depth := mha.Depth

	// 1. Undo step 8, the output projection. Gradient w.r.t.
	//    its input:
	//    grad·Weightsᵀ, reshaped [b, s, dim] -> [b, s, heads, depth]
	//    -> [b, heads, s, depth].
	weightsT, wtErr := mha.OutputLinear.Weights.Transpose(0, 1)
	if wtErr != nil {
		return fmt.Errorf("MHA backward: transpose output weights failed: %w", wtErr)
	}
	batchSeq := batchSize * seqLength
	gradFlat := NewTensor([]int{batchSeq, dimModel}, mha.attentionOutput.Grad.Data, false)
	gradContextFlat, matErr := gradFlat.MatMul(weightsT)
	if matErr != nil {
		return fmt.Errorf("MHA backward: grad @ OutputWeights^T failed: %w", matErr)
	}
	gradContext3D := NewTensor([]int{batchSize, seqLength, dimModel}, gradContextFlat.Data, false)
	gradReshaped, reshErr := gradContext3D.Reshape([]int{batchSize, seqLength, numHeads, depth})
	if reshErr != nil {
		return fmt.Errorf("MHA backward: reshape grad failed: %w", reshErr)
	}
	gradBeforeConcat, transpErr := gradReshaped.Transpose(1, 2)
	if transpErr != nil {
		weightsT.Release()
		gradFlat.Release()
		gradContextFlat.Release()
		gradContext3D.Release()
		gradReshaped.Release()
		return fmt.Errorf("MHA backward: transpose grad failed: %w", transpErr)
	}
	weightsT.Release()
	gradFlat.Release()
	gradContextFlat.Release()
	gradContext3D.Release()
	gradReshaped.Release()

	// 2. Undo step 7, the mixing: through the
	//    attentionWeights·V multiply.
	vTransposed, _ := mha.v.Transpose(2, 3)
	gradAttentionWeights, _ := gradBeforeConcat.MatMul(vTransposed)
	vTransposed.Release()
	if len(gradAttentionWeights.Data) != len(mha.attentionWeights.Data) {
		return fmt.Errorf("MHA backward: gradAttentionWeights size mismatch: %d vs %d", len(gradAttentionWeights.Data), len(mha.attentionWeights.Data))
	}

	if mha.attentionWeights.RequiresGrad {
		if mha.attentionWeights.Grad == nil {
			mha.attentionWeights.Grad = NewTensor(mha.attentionWeights.Shape, make([]float32, len(mha.attentionWeights.Data)), false)
		}
		safeAccumulate(mha.attentionWeights.Grad.Data, gradAttentionWeights.Data)
	}

	attentionWeightsTransposed, _ := mha.attentionWeights.Transpose(2, 3)
	gradV_per_head, _ := attentionWeightsTransposed.MatMul(gradBeforeConcat)
	attentionWeightsTransposed.Release()

	if mha.v.RequiresGrad {
		if mha.v.Grad == nil {
			mha.v.Grad = NewTensor(mha.v.Shape, make([]float32, len(mha.v.Data)), false)
		}
		safeAccumulate(mha.v.Grad.Data, gradV_per_head.Data)
	}
	gradV_per_head.Release()

	// 3. Undo step 6, the softmax: dL/dS[i] = P[i]·(dL/dP[i] −
	// dot(dL/dP, P)), one row at a time.
	var gradAttentionScores *Tensor
	{
		attScoresShape := mha.attentionWeights.Shape // [b, h, s, s]
		b0 := attScoresShape[0]
		h0 := attScoresShape[1]
		s0 := attScoresShape[2]
		s1 := attScoresShape[3]
		gradScoresData := make([]float32, len(mha.attentionWeights.Data))
		for b := range b0 {
			for h := range h0 {
				for i := range s0 {
					base := (b*h0*s0 + h*s0 + i) * s1
					p := mha.attentionWeights.Data[base : base+s1]
					dp := gradAttentionWeights.Data[base : base+s1]
					out := gradScoresData[base : base+s1]
					SoftmaxBackwardRow(p, dp, out)
				}
			}
		}
		gradAttentionScores = NewTensor(attScoresShape, gradScoresData, false)
	}
	gradAttentionWeights.Release()

	// 4. Undo step 4, the shrinking: through the
	//    1/sqrt(HeadDim) scaling.
	scale := float32(1.0 / math.Sqrt(float64(mha.HeadDim)))
	scaledGradScoresData := make([]float32, len(gradAttentionScores.Data))
	MulScalar(gradAttentionScores.Data, scale, scaledGradScoresData)
	gradAttentionScores = NewTensor(gradAttentionScores.Shape, scaledGradScoresData, false)

	// 5. Undo step 3, the scoring: through the Q·Kᵀ multiply.
	// When K was stored flat —
	// [batch, dim] against a [batch, N, N] or [batch, 1, N, N]
	// score gradient — broadcast it over the sequence (and
	// heads) first so the shapes line up.
	kForMatMul := mha.k
	if (len(gradAttentionScores.Shape) == 3 || len(gradAttentionScores.Shape) == 4) && len(mha.k.Shape) == 2 {
		b := gradAttentionScores.Shape[0]
		var kSeq int
		if len(gradAttentionScores.Shape) == 3 {
			kSeq = gradAttentionScores.Shape[2]
		} else {
			kSeq = gradAttentionScores.Shape[3]
		}
		dim := mha.k.Shape[1]

		if kSeq > 1 {
			newData := make([]float32, b*kSeq*dim)
			for i := 0; i < b; i++ {
				srcStart := i * dim
				if srcStart+dim > len(mha.k.Data) {
					continue
				}
				src := mha.k.Data[srcStart : srcStart+dim] // [dim]
				for s := 0; s < kSeq; s++ {
					dstStart := (i*kSeq + s) * dim
					copy(newData[dstStart:dstStart+dim], src)
				}
			}

			if len(gradAttentionScores.Shape) == 4 {
				// Broadcast over heads: [b, h, kSeq, dim]
				h := gradAttentionScores.Shape[1]
				fullData := make([]float32, b*h*kSeq*dim)
				chunkSize := kSeq * dim
				for i := 0; i < b; i++ {
					srcChunk := newData[i*chunkSize : (i+1)*chunkSize]
					for j := 0; j < h; j++ {
						dstStart := (i*h + j) * chunkSize
						copy(fullData[dstStart:dstStart+chunkSize], srcChunk)
					}
				}
				kForMatMul = NewTensor([]int{b, h, kSeq, dim}, fullData, mha.k.RequiresGrad)
			} else {
				kForMatMul = NewTensor([]int{b, kSeq, dim}, newData, mha.k.RequiresGrad)
			}
		}
	}
	gradQ_per_head, err := gradAttentionScores.MatMul(kForMatMul)
	if err != nil {
		return fmt.Errorf("MHA backward: gradQ MatMul failed: %w", err)
	}
	if mha.q.RequiresGrad {
		if mha.q.Grad == nil {
			mha.q.Grad = NewTensor(mha.q.Shape, make([]float32, len(mha.q.Data)), false)
		}
		safeAccumulate(mha.q.Grad.Data, gradQ_per_head.Data)
	}

	gradScoresTransposed, _ := gradAttentionScores.Transpose(2, 3)

	// The same broadcast for Q, against the transposed gradient.
	qForMatMul := mha.q
	if (len(gradScoresTransposed.Shape) == 3 || len(gradScoresTransposed.Shape) == 4) && len(mha.q.Shape) == 2 {
		b := gradScoresTransposed.Shape[0]
		var qSeq int
		if len(gradScoresTransposed.Shape) == 3 {
			qSeq = gradScoresTransposed.Shape[2]
		} else {
			qSeq = gradScoresTransposed.Shape[3]
		}
		dim := mha.q.Shape[1]

		if qSeq > 1 {
			newData := make([]float32, b*qSeq*dim)
			for i := 0; i < b; i++ {
				srcStart := i * dim
				if srcStart+dim > len(mha.q.Data) {
					continue
				}
				src := mha.q.Data[srcStart : srcStart+dim] // [dim]
				for s := 0; s < qSeq; s++ {
					dstStart := (i*qSeq + s) * dim
					copy(newData[dstStart:dstStart+dim], src)
				}
			}

			if len(gradScoresTransposed.Shape) == 4 {
				// Broadcast over heads: [b, h, qSeq, dim]
				h := gradScoresTransposed.Shape[1]
				fullData := make([]float32, b*h*qSeq*dim)
				chunkSize := qSeq * dim
				for i := 0; i < b; i++ {
					srcChunk := newData[i*chunkSize : (i+1)*chunkSize]
					for j := 0; j < h; j++ {
						dstStart := (i*h + j) * chunkSize
						copy(fullData[dstStart:dstStart+chunkSize], srcChunk)
					}
				}
				qForMatMul = NewTensor([]int{b, h, qSeq, dim}, fullData, mha.q.RequiresGrad)
			} else {
				qForMatMul = NewTensor([]int{b, qSeq, dim}, newData, mha.q.RequiresGrad)
			}
		}
	}
	gradK_per_head, err := gradScoresTransposed.MatMul(qForMatMul)
	if err != nil {
		return fmt.Errorf("MHA backward: gradK MatMul failed: %w", err)
	}
	if mha.k.RequiresGrad {
		if mha.k.Grad == nil {
			mha.k.Grad = NewTensor(mha.k.Shape, make([]float32, len(mha.k.Data)), false)
		}
		safeAccumulate(mha.k.Grad.Data, gradK_per_head.Data)
	}

	// 6. Undo steps 2 and 1: merge the per-head gradients
	// ([b, h, s, d] -> [b, s, dim]) and hand them to the
	// projection layers, which blame the input from there.
	if mha.q.Grad != nil {
		qGradTransposed, _ := mha.q.Grad.Transpose(1, 2)
		gradQCombined, _ := qGradTransposed.Reshape([]int{batchSize, seqLength, dimModel})
		err = mha.QueryLinear.Backward(gradQCombined)
		if err != nil {
			return err
		}
	}

	if mha.k.Grad != nil {
		kGradTransposed, _ := mha.k.Grad.Transpose(1, 2)
		gradKCombined, _ := kGradTransposed.Reshape([]int{batchSize, seqLength, dimModel})
		err = mha.KeyLinear.Backward(gradKCombined)
		if err != nil {
			return err
		}
	}

	if mha.v.Grad != nil {
		vGradTransposed, _ := mha.v.Grad.Transpose(1, 2)
		gradVCombined, _ := vGradTransposed.Reshape([]int{batchSize, seqLength, dimModel})
		err = mha.ValueLinear.Backward(gradVCombined)
		if err != nil {
			return err
		}
	}

	return nil
}

// Forward runs self-attention over a single input of shape
// [batch, seqLength, DimModel]: the input is query, key and
// value at once, and its Mask, if set, is added to the scores
// before the softmax. The eight steps are the ones told at
// the top of this file; the banners below match them. The
// intermediates are saved for Backward.
func (mha *MultiHeadAttention) Forward(inputs ...*Tensor) (*Tensor, error) {
	if len(inputs) != 1 {
		return nil, fmt.Errorf("MultiHeadAttention.Forward expects 1 input, got %d", len(inputs))
	}
	value := inputs[0]

	query := value
	key := value
	mask := value.Mask

	mha.inputTensor = query

	batchSize := query.Shape[0]
	qSeqLength := query.Shape[1]
	kvSeqLength := key.Shape[1]

	// Step 1 — make the three copies: every word writes a
	// question, a label and its content (Q, K and V).
	q, err := mha.QueryLinear.Forward(query)
	if err != nil {
		return nil, fmt.Errorf("multihead attention query linear failed: %w", err)
	}
	k, err := mha.KeyLinear.Forward(key)
	if err != nil {
		return nil, fmt.Errorf("multihead attention key linear failed: %w", err)
	}
	v, err := mha.ValueLinear.Forward(value)
	if err != nil {
		return nil, fmt.Errorf("multihead attention value linear failed: %w", err)
	}

	// Step 2 — split each copy into heads:
	// [batch, seq, dim] -> [batch, heads, seq, headDim].
	qReshaped, err := q.Reshape([]int{batchSize, qSeqLength, mha.NumHeads, mha.HeadDim})
	if err != nil {
		return nil, fmt.Errorf("failed to reshape query tensor: %w", err)
	}

	qTransposed, err := qReshaped.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose query tensor: %w", err)
	}
	mha.q = qTransposed

	kReshaped, err := k.Reshape([]int{batchSize, kvSeqLength, mha.NumHeads, mha.HeadDim})
	if err != nil {
		return nil, fmt.Errorf("failed to reshape key tensor: %w", err)
	}

	kTransposed, err := kReshaped.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose key tensor: %w", err)
	}
	mha.k = kTransposed

	vReshaped, err := v.Reshape([]int{batchSize, kvSeqLength, mha.NumHeads, mha.HeadDim})
	if err != nil {
		return nil, fmt.Errorf("failed to reshape value tensor: %w", err)
	}

	vTransposed, err := vReshaped.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose value tensor: %w", err)
	}
	mha.v = vTransposed

	// Step 3 — score the matches: Q·Kᵀ, with Kᵀ of shape
	// [batch, heads, headDim, kvSeq].
	kT_Transposed, err := kTransposed.Transpose(2, 3)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose key tensor for multiplication: %w", err)
	}

	attentionScores, err := qTransposed.MatMul(kT_Transposed)
	if err != nil {
		return nil, fmt.Errorf("failed to calculate attention scores (Q@K^T): %w", err)
	}
	for i, val := range attentionScores.Data {
		if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
			return nil, fmt.Errorf("attentionScores contains NaN or Inf at index %d", i)
		}
	}
	mha.attentionScores = attentionScores

	// Step 4 — shrink the scores by 1/sqrt(headDim), so big
	// numbers cannot shout down the rest.
	scale := float32(1.0 / math.Sqrt(float64(mha.HeadDim)))
	scaledAttentionScores, err := attentionScores.MulScalar(scale)
	if err != nil {
		return nil, fmt.Errorf("failed to scale attention scores: %w", err)
	}
	for i, val := range scaledAttentionScores.Data {
		if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
			return nil, fmt.Errorf("scaledAttentionScores contains NaN or Inf at index %d", i)
		}
	}

	// Step 5 — apply the mask, if any: masked positions carry
	// large negative values, so the softmax below gives them
	// no weight.
	if mask != nil {
		maskedAttentionScores, err := scaledAttentionScores.AddWithBroadcast(mask)
		if err != nil {
			return nil, fmt.Errorf("failed to apply mask to attention scores: %w", err)
		}
		scaledAttentionScores = maskedAttentionScores
	}

	// Step 6 — softmax along the last dimension turns each
	// row of scores into shares that add up to 1: the
	// attention weights.
	attentionWeights, err := scaledAttentionScores.Softmax(len(scaledAttentionScores.Shape) - 1)
	if err != nil {
		return nil, fmt.Errorf("failed to apply softmax to attention scores: %w", err)
	}
	mha.attentionWeights = attentionWeights

	// Step 7 — mix the content: every word takes the blend of
	// all words' values, weighted by its shares (weights·V).
	contextLayer, err := attentionWeights.MatMul(vTransposed)
	if err != nil {
		return nil, fmt.Errorf("failed to calculate context layer (Attention@V): %w", err)
	}

	mha.attentionOutputBeforeConcat = contextLayer

	// Step 8 — join the heads back to [batch, qSeq, DimModel]
	// and run the output projection.
	contextLayerTransposed, err := contextLayer.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose context layer: %w", err)
	}

	outputShape := []int{batchSize, qSeqLength, mha.DimModel}
	contextLayerReshaped, err := contextLayerTransposed.Reshape(outputShape)
	if err != nil {
		return nil, fmt.Errorf("failed to reshape context layer: %w", err)
	}

	output, err := mha.OutputLinear.Forward(contextLayerReshaped)
	if err != nil {
		return nil, fmt.Errorf("multihead attention output linear failed: %w", err)
	}

	outputRequiresGrad := query.RequiresGrad || key.RequiresGrad || value.RequiresGrad ||
		mha.QueryLinear.Weights.RequiresGrad || (mha.QueryLinear.Biases != nil && mha.QueryLinear.Biases.RequiresGrad) ||
		mha.KeyLinear.Weights.RequiresGrad || (mha.KeyLinear.Biases != nil && mha.KeyLinear.Biases.RequiresGrad) ||
		mha.ValueLinear.Weights.RequiresGrad || (mha.ValueLinear.Biases != nil && mha.ValueLinear.Biases.RequiresGrad) ||
		mha.OutputLinear.Weights.RequiresGrad || (mha.OutputLinear.Biases != nil && mha.OutputLinear.Biases.RequiresGrad)

	output.RequiresGrad = outputRequiresGrad
	if output.RequiresGrad {
		output.Creator = mha
	}

	mha.attentionOutput = output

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
	if mha.QueryLinear != nil {
		mha.QueryLinear.SetMode(training)
	}
	if mha.KeyLinear != nil {
		mha.KeyLinear.SetMode(training)
	}
	if mha.ValueLinear != nil {
		mha.ValueLinear.SetMode(training)
	}
	if mha.OutputLinear != nil {
		mha.OutputLinear.SetMode(training)
	}
}
