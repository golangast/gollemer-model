// Package tensor provides the float32 tensor and the autograd
// operations the transformer is built from: each operation
// records its inputs and knows how to pass a gradient back
// through itself.
//
// New here? This folder's README tours every file in plain
// words and says which ones to skip.
//
// Layer 2 of 4 (the model) — see the repository map in the README.
package tensor

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
)

// The idea.
//
// A tensor is a box of numbers that remembers what made it.
// The numbers are the guess work: a weight, a word turned
// into numbers, a prediction. The memory is one line long —
// which operation made this box, and from which boxes —
// but every box carries it, so the boxes form a chain back
// to the ones nobody made: the inputs and the weights.
// That chain is the whole trick. When a guess turns out
// wrong, the chain can be walked backwards and each box's
// share of the blame worked out on the way. Nobody works
// out a gradient by hand. That is autograd.
//
// The words used here, in plain terms:
//
//   - tensor — the box itself: its numbers (Data), held as
//     one flat row, and its Shape, which says how the row
//     folds into rows, grids, or bigger stacks.
//   - shape — the size along each direction: [2] is two
//     numbers in a row, [2, 3] is 2 rows of 3.
//   - gradient — a box's share of the blame, called Grad
//     in the code. It has the same shape as the box it
//     blames: one blame number per number in the box.
//   - leaf — a box no operation made: an input, or a
//     weight the training nudges. A leaf has no Creator,
//     so the backward walk stops there — and its Grad is
//     the answer training was after.
//   - creator / operation — the memory. Creator is the
//     operation that made this box, recorded on it when
//     the result needs gradients. Operations themselves
//     are told in operation.go.
//
// Backward, on a tensor, is five steps:
//
//  1. Collect the chain: start from this tensor and follow
//     each Creator to its inputs, and theirs in turn,
//     noting every tensor reached, once each.
//  2. Put the collected tensors in order, by reversing
//     the list the walk made.
//  3. Give every tensor in the list a Grad of zeros, if
//     it does not have one yet.
//  4. Seed the blame: copy the gradient handed to
//     Backward into this tensor's own Grad.
//  5. Walk the list from the end back to the start. Each
//     tensor with a Creator hands its Grad to that
//     operation, which adds blame into its inputs' Grad —
//     in proportion to how much each input caused the
//     result. Leaves have no Creator, so nothing hands
//     blame past them.
//
// The same thing at the smallest size that shows it: two
// boxes of 2 numbers, multiplied together. Shapes only;
// the blame rule for this one operation is in
// elementwise.go, beside Mul.
//
//	input, weight   [2]   two leaves: no Creator
//	product         [2]   made by Mul; its Creator
//	                      remembers both leaves
//	Backward(grad)  [2]   one blame number per product
//	                      number, handed in
//	input.Grad,     [2]   each leaf's share, added
//	weight.Grad           into its Grad by the operation
//
// A tensor used twice is blamed twice and the shares add:
// operations add into Grad, they do not replace it. That
// is why step 3 only fills in a Grad that is missing, and
// why ZeroGrad exists — a fresh round of blame starts by
// clearing the old.

// A Device is the hardware a tensor's data resides on.
type Device int

const (
	CPU Device = iota
	GPU
)

// An Operation is one node in the computation graph: it
// knows its inputs and how to pass a gradient back through
// itself.
type Operation interface {
	Inputs() []*Tensor
	Backward(grad *Tensor) error
}

// A Tensor is a multi-dimensional array of float32 values,
// plus the autograd state to train it. The gob:"-" fields
// are working state, not data: a loaded tensor rebuilds them.
type Tensor struct {
	Data         []float32
	Shape        []int
	Device       Device
	Grad         *Tensor `gob:"-"`
	Mask         *Tensor
	timidMask    []bool    `gob:"-"` // stagnant weights, one entry per parameter
	accGrads     []float32 `gob:"-"` // accumulated gradient velocity
	Creator      Operation `gob:"-"`
	RequiresGrad bool
	Operation    Operation `gob:"-"`
	IsRouter     bool      // router tensors train at a different learning rate

	needsSyncHost bool `gob:"-"`
	gpuData       any  `gob:"-"`
	gpuSync       bool `gob:"-"`
}

// GobEncode implements gob.GobEncoder. The layout is the
// shape, the data, the RequiresGrad flag, and the mask if
// any; gradients and the computation graph are not saved.
func (t *Tensor) GobEncode() ([]byte, error) {
	var buf bytes.Buffer

	shapeLen := int32(len(t.Shape))
	if err := binary.Write(&buf, binary.LittleEndian, shapeLen); err != nil {
		return nil, err
	}
	for _, dim := range t.Shape {
		if err := binary.Write(&buf, binary.LittleEndian, int32(dim)); err != nil {
			return nil, err
		}
	}

	dataLen := int32(len(t.Data))
	if err := binary.Write(&buf, binary.LittleEndian, dataLen); err != nil {
		return nil, err
	}
	if err := binary.Write(&buf, binary.LittleEndian, t.Data); err != nil {
		return nil, err
	}

	var reqGradByte byte
	if t.RequiresGrad {
		reqGradByte = 1
	}
	if err := buf.WriteByte(reqGradByte); err != nil {
		return nil, err
	}

	if t.Mask == nil {
		if err := buf.WriteByte(0); err != nil {
			return nil, err
		}
	} else {
		if err := buf.WriteByte(1); err != nil {
			return nil, err
		}
		maskBytes, err := t.Mask.GobEncode()
		if err != nil {
			return nil, err
		}
		maskLen := int32(len(maskBytes))
		if err := binary.Write(&buf, binary.LittleEndian, maskLen); err != nil {
			return nil, err
		}
		if _, err := buf.Write(maskBytes); err != nil {
			return nil, err
		}
	}

	return buf.Bytes(), nil
}

// GobDecode implements gob.GobDecoder, reading the layout
// GobEncode writes.
func (t *Tensor) GobDecode(data []byte) error {
	reader := bytes.NewReader(data)

	var shapeLen int32
	if err := binary.Read(reader, binary.LittleEndian, &shapeLen); err != nil {
		return err
	}
	t.Shape = make([]int, shapeLen)
	for i := range t.Shape {
		var dim int32
		if err := binary.Read(reader, binary.LittleEndian, &dim); err != nil {
			return err
		}
		t.Shape[i] = int(dim)
	}

	var dataLen int32
	if err := binary.Read(reader, binary.LittleEndian, &dataLen); err != nil {
		return err
	}
	t.Data = make([]float32, dataLen)
	if err := binary.Read(reader, binary.LittleEndian, t.Data); err != nil {
		return err
	}

	reqGradByte, err := reader.ReadByte()
	if err != nil {
		return err
	}
	t.RequiresGrad = reqGradByte == 1

	maskFlag, err := reader.ReadByte()
	if err != nil {
		return err
	}
	if maskFlag == 0 {
		t.Mask = nil
	} else {
		var maskLen int32
		if err := binary.Read(reader, binary.LittleEndian, &maskLen); err != nil {
			return err
		}
		maskBytes := make([]byte, maskLen)
		if _, err := reader.Read(maskBytes); err != nil {
			return err
		}
		t.Mask = &Tensor{}
		if err := t.Mask.GobDecode(maskBytes); err != nil {
			return err
		}
	}

	t.Device = CPU // decoded tensors start on the CPU
	return nil
}

// NewTensor returns a tensor with the given shape on the
// CPU. Nil data makes a zero tensor of the shape's size.
func NewTensor(shape []int, data []float32, requiresGrad bool) *Tensor {
	if data == nil {
		size := 1
		for _, dim := range shape {
			size *= dim
		}
		data = make([]float32, size)
	}
	return &Tensor{
		Data:         data,
		Shape:        shape,
		Device:       CPU,
		RequiresGrad: requiresGrad,
	}
}

// TimidMask returns the stagnant weight mask.
func (t *Tensor) TimidMask() []bool {
	return t.timidMask
}

// SetTimidMask sets the stagnant weight mask.
func (t *Tensor) SetTimidMask(mask []bool) {
	t.timidMask = mask
}

// AccGrads returns the accumulated gradients.
func (t *Tensor) AccGrads() []float32 {
	return t.accGrads
}

// SetAccGrads sets the accumulated gradients.
func (t *Tensor) SetAccGrads(grads []float32) {
	t.accGrads = grads
}

// Clone makes a deep copy of the data and shape. The copy
// starts with no gradient and no creator: a new leaf in
// the graph.
func (t *Tensor) Clone() *Tensor {
	newData := make([]float32, len(t.Data))
	copy(newData, t.Data)
	newShape := make([]int, len(t.Shape))
	copy(newShape, t.Shape)

	return &Tensor{
		Data:         newData,
		Shape:        newShape,
		Device:       t.Device,
		RequiresGrad: t.RequiresGrad,
		Grad:         nil,
		Creator:      nil,
	}
}

// SyncToHost is a no-op: no build overrides it, and the
// data callers read is already on the host.
func (t *Tensor) SyncToHost() {
}

// SetNeedsSyncHost is a no-op, like SyncToHost.
func (t *Tensor) SetNeedsSyncHost(needs bool) {
}

// ZeroGrad resets the gradient of the tensor to zeros.
func (t *Tensor) ZeroGrad() {
	if t.RequiresGrad {
		if t.Grad == nil {
			t.Grad = NewTensor(t.Shape, make([]float32, len(t.Data)), false)
		} else {
			for i := range t.Grad.Data {
				t.Grad.Data[i] = 0
			}
		}
	}
}

// L2Norm returns the L2 (Euclidean) norm of the tensor's data.
func (t *Tensor) L2Norm() float32 {
	if len(t.Data) == 0 {
		return 0
	}
	var normSq float64
	for _, v := range t.Data {
		normSq += float64(v * v)
	}
	return float32(math.Sqrt(normSq))
}

// ClipGrad performs L2-norm based gradient clipping on the tensor's data.
func (t *Tensor) ClipGrad(maxNorm float32) {
	if len(t.Data) == 0 {
		return
	}
	norm := float32(0.0)
	for _, v := range t.Data {
		norm += v * v
	}
	norm = float32(math.Sqrt(float64(norm)))
	if norm > maxNorm {
		scale := maxNorm / (norm + 1e-9)
		for i := range t.Data {
			t.Data[i] *= scale
		}
	}
}

// Inputs satisfies Operation: a tensor is a leaf, so it has
// no inputs.
func (t *Tensor) Inputs() []*Tensor {
	return []*Tensor{}
}

const UnrollFactor = 4

// calculateStrides returns the row-major strides of a shape.
func calculateStrides(shape []int) []int {
	strides := make([]int, len(shape))
	stride := 1
	for i := len(shape) - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= shape[i]
	}
	return strides
}

// getCoords converts a flat index to coordinates in a shape.
func getCoords(flatIndex int, shape, strides []int) []int {
	coords := make([]int, len(shape))
	tempIdx := flatIndex
	for dim := range shape {
		coords[dim] = tempIdx / strides[dim]
		tempIdx %= strides[dim]
	}
	return coords
}

// Backward performs backpropagation starting from this tensor.
func (t *Tensor) Backward(grad *Tensor) error {
	// Step 1 — collect the chain: follow each Creator to
	// its inputs, and theirs in turn, once each.
	topo := []*Tensor{}
	visited := map[*Tensor]bool{}
	stack := []*Tensor{}

	stack = append(stack, t)

	for len(stack) > 0 {
		v := stack[len(stack)-1]
		stack = stack[:len(stack)-1]

		if v == nil || visited[v] {
			continue
		}
		visited[v] = true

		if v.Creator != nil {
			for _, child := range v.Creator.Inputs() {
				if !visited[child] {
					stack = append(stack, child)
				}
			}
		}
		topo = append(topo, v)
	}

	// Step 2 — put the collected tensors in order.
	// The DFS above collects the order backwards; reverse it.
	for i, j := 0, len(topo)-1; i < j; i, j = i+1, j-1 {
		topo[i], topo[j] = topo[j], topo[i]
	}

	// Step 3 — give every tensor in the list a Grad of
	// zeros, if it does not have one yet.
	for _, v := range topo {
		if v.Grad == nil {
			v.Grad = NewTensor(v.Shape, make([]float32, len(v.Data)), false)
		}
	}

	// Step 4 — seed the blame.
	// Seed the output's gradient with the incoming one.
	if t.Grad == nil {
		t.Grad = NewTensor(t.Shape, make([]float32, len(t.Data)), false)
	}
	copy(t.Grad.Data, grad.Data)

	// Step 5 — walk the list from the end back to the
	// start: each Creator hands its tensor's blame on to
	// its inputs. Leaves have no Creator, so the walk
	// ends there.
	for i := len(topo) - 1; i >= 0; i-- {
		v := topo[i]
		if v.Creator != nil {

			err := v.Creator.Backward(v.Grad)
			if err != nil {
				return fmt.Errorf("error during backward pass for tensor with shape %v: %w", v.Shape, err)
			}
		}
	}
	return nil
}

// Get returns the element at the given indices. It panics
// if the indices do not match the shape.
func (t *Tensor) Get(indices []int) float32 {
	if len(indices) != len(t.Shape) {
		panic(fmt.Sprintf("Get: number of indices %d does not match tensor dimensions %d", len(indices), len(t.Shape)))
	}
	strides := calculateStrides(t.Shape)
	flatIndex := 0
	for i, index := range indices {
		if index < 0 || index >= t.Shape[i] {
			panic(fmt.Sprintf("Get: index %d out of bounds for dimension %d (size %d)", index, i, t.Shape[i]))
		}
		flatIndex += index * strides[i]
	}
	return t.Data[flatIndex]
}

// Set writes value at the given indices, with the same
// panics as Get.
func (t *Tensor) Set(indices []int, value float32) {
	if len(indices) != len(t.Shape) {
		panic(fmt.Sprintf("Set: number of indices %d does not match tensor dimensions %d", len(indices), len(t.Shape)))
	}
	strides := calculateStrides(t.Shape)
	flatIndex := 0
	for i, index := range indices {
		if index < 0 || index >= t.Shape[i] {
			panic(fmt.Sprintf("Set: index %d out of bounds for dimension %d (size %d)", index, i, t.Shape[i]))
		}
		flatIndex += index * strides[i]
	}
	t.Data[flatIndex] = value
}

// CopyFrom copies data from another tensor into this one.
func (t *Tensor) CopyFrom(other *Tensor) {
	if t == nil || other == nil {
		return
	}
	if len(t.Data) == len(other.Data) {
		copy(t.Data, other.Data)
	}
}

// MultiplyScalar multiplies each element in the tensor by a scalar.
func (t *Tensor) MultiplyScalar(s float32) *Tensor {
	if t == nil {
		return nil
	}
	newData := make([]float32, len(t.Data))
	for i, v := range t.Data {
		newData[i] = v * s
	}
	return NewTensor(t.Shape, newData, false)
}

// Scale is an alias for MultiplyScalar.
func (t *Tensor) Scale(s float32) *Tensor {
	return t.MultiplyScalar(s)
}
