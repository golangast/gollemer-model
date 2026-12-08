package nn

import (
	"encoding/gob"
	"fmt"
	"log"
	"math/rand"
	"time"

	. "github.com/golangast/gollemer-model/tensor"
)

// An Embedding is a token embedding layer: a lookup table from
// token IDs to vectors.
type Embedding struct {
	RequiresGrad    bool
	DimModel        int
	VocabSize       int
	Weight          *Tensor
	ControlTokenIDs map[int]bool // Control/prefix tokens, scaled down in Forward and Backward

	// Saved by Forward for Backward.
	inputTokenIDs []int
	inputShape    []int
	inputTensor   *Tensor
}

// NewEmbedding creates an Embedding with weights drawn
// uniformly from [-0.1, 0.1].
func NewEmbedding(vocabSize, dimModel int) *Embedding {
	weightsShape := []int{vocabSize, dimModel}
	weightsData := make([]float32, vocabSize*dimModel)
	for i := range weightsData {
		weightsData[i] = (rand.Float32()*2 - 1) * 0.1
	}
	weights := NewTensor(weightsShape, weightsData, true)
	weights.RequiresGrad = true

	return &Embedding{
		Weight:          weights,
		DimModel:        dimModel,
		VocabSize:       vocabSize,
		ControlTokenIDs: make(map[int]bool),
	}
}

// Parameters returns all learnable parameters of the layer.
func (e *Embedding) Parameters() []*Tensor {
	return []*Tensor{e.Weight}
}

// ToGPU moves the layer's parameters to the GPU.
func (e *Embedding) ToGPU() {
	if e.Weight != nil {
		e.Weight.ToGPU()
	}
}

// ClearState clears the intermediate states to free memory.
func (e *Embedding) ClearState() {
	if e.inputTensor != nil {
		e.inputTensor.Release()
	}
	e.inputTensor = nil
	e.inputTokenIDs = nil
}

// SetInput records the input for Backward, for callers that
// reuse the layer in a loop (an RNN, say) instead of calling
// Forward each step.
func (e *Embedding) SetInput(input *Tensor) {
	e.inputShape = input.Shape
	e.inputTensor = input
	if e.inputTokenIDs == nil || len(e.inputTokenIDs) != len(input.Data) {
		e.inputTokenIDs = make([]int, len(input.Data))
	}
	for i, v := range input.Data {
		e.inputTokenIDs[i] = int(v)
	}
}

// Backward accumulates grad into the weight rows of the tokens
// Forward saw: each token's row collects the gradients of every
// position where the token appeared. Control tokens accumulate
// at 0.1 scale, matching Forward.
func (e *Embedding) Backward(grad *Tensor) error {
	if grad == nil || grad.Data == nil {
		return nil
	}

	if e.Weight == nil || !e.Weight.RequiresGrad {
		log.Printf("Embedding.Backward: Embedding weights do not require gradients. Returning.\n")
		return nil
	}
	if e.inputTokenIDs == nil || len(e.inputTokenIDs) != len(grad.Data)/e.Weight.Shape[1] {
		return fmt.Errorf("Embedding backward called before forward or with mismatched input/gradient shapes")
	}

	vocabSize := e.Weight.Shape[0]
	dimModel := e.Weight.Shape[1]
	batchSize := e.inputShape[0]
	seqLength := e.inputShape[1]

	if e.Weight.Grad == nil {
		e.Weight.Grad = NewTensor(e.Weight.Shape, make([]float32, len(e.Weight.Data)), false)
		e.Weight.Grad.RequiresGrad = false
	}

	// grad has the shape of Forward's output:
	// [batchSize, seqLength, dimModel], walked flat.
	gradFlatIndex := 0
	for i := range batchSize {
		for j := range seqLength {
			tokenID := e.inputTokenIDs[i*seqLength+j]
			if tokenID < 0 || tokenID >= vocabSize {
				// Cannot happen after a clean Forward; check anyway.
				log.Printf("Warning: Invalid token ID %d encountered during Embedding backward.\n", tokenID)
				continue
			}

			embeddingGradStart := tokenID * dimModel
			gradVectorStart := gradFlatIndex

			scale := float32(1.0)
			if e.ControlTokenIDs != nil && e.ControlTokenIDs[tokenID] {
				scale = 0.1
			}

			for k := range dimModel {
				if embeddingGradStart+k >= len(e.Weight.Grad.Data) || gradVectorStart+k >= len(grad.Data) || embeddingGradStart+k < 0 || gradVectorStart+k < 0 {
					return fmt.Errorf("gradient data index out of bounds during Embedding backward accumulation")
				}
				e.Weight.Grad.Data[embeddingGradStart+k] += grad.Data[gradVectorStart+k] * scale
			}

			gradFlatIndex += dimModel
		}
	}
	return nil
}

// Inputs returns the stored input tensor, or nothing: the
// input is token IDs, not a node in the backprop graph.
func (e *Embedding) Inputs() []*Tensor {
	if e.inputTensor != nil {
		return []*Tensor{e.inputTensor}
	}
	return []*Tensor{}
}

// Forward looks up the embedding of each token ID in inputIDs,
// a [batchSize, seqLength] tensor whose elements are token IDs.
// The result is [batchSize, seqLength, DimModel].
func (e *Embedding) Forward(inputIDs *Tensor) (*Tensor, error) {
	if len(inputIDs.Shape) != 2 {
		return nil, fmt.Errorf("embedding input must be 2D, got %v", inputIDs.Shape)
	}

	// Save the IDs for Backward.
	e.inputShape = inputIDs.Shape
	e.inputTensor = inputIDs
	if e.inputTokenIDs == nil || len(e.inputTokenIDs) != len(inputIDs.Data) {
		e.inputTokenIDs = make([]int, len(inputIDs.Data))
	}

	batchSize := inputIDs.Shape[0]
	seqLength := inputIDs.Shape[1]

	outputShape := []int{batchSize, seqLength, e.DimModel}
	outputData := make([]float32, batchSize*seqLength*e.DimModel)

	for i, idAsFloat := range inputIDs.Data {
		tokenID := int(idAsFloat)
		e.inputTokenIDs[i] = tokenID

		// An out-of-vocabulary ID (a vocab mismatch between two
		// models sharing this layer) falls back to UNK, token 1,
		// or to 0 when the vocabulary is too small even for that.
		if tokenID < 0 || tokenID >= e.VocabSize {
			log.Printf("Warning: token ID %d is out of vocabulary range [0, %d). Forcing fallback to UNK.", tokenID, e.VocabSize)
			tokenID = 1
			if tokenID >= e.VocabSize {
				tokenID = 0
			}
		}

		weightsOffset := tokenID * e.DimModel
		outputOffset := i * e.DimModel
		copy(outputData[outputOffset:outputOffset+e.DimModel], e.Weight.Data[weightsOffset:weightsOffset+e.DimModel])

		// Control tokens are scaled down so a prefix cannot
		// overpower the tokens that carry the meaning.
		if e.ControlTokenIDs != nil && e.ControlTokenIDs[tokenID] {
			for d := 0; d < e.DimModel; d++ {
				outputData[outputOffset+d] *= 0.1
			}
		}
	}
	outputTensor := NewTensor(outputShape, outputData, e.Weight.RequiresGrad)
	if outputTensor.RequiresGrad {
		outputTensor.Creator = e
	}
	return outputTensor, nil
}

func init() {
	gob.Register(&Embedding{})
	rand.Seed(time.Now().UnixNano())
}
