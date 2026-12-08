// Step 1 — a box of numbers.
//
// Step 0 learned with four loose numbers. Real models juggle
// millions, so the numbers need a box: one place that holds
// them all, knows their shape, and does arithmetic on the
// whole box at once. That box is a tensor, and in this step
// you build the smallest honest one: data, a shape, adding,
// multiplying, and printing.
//
// Your box does not remember anything; the real engine's
// boxes remember which operation made them, and that memory
// is what lets blame travel backwards. That is step 2's job.
//
// Type it, then run it:
//
//	go run ./build-your-own/step01_a_box_of_numbers
package main

import (
	"fmt"
	"strings"
)

// Tensor is the box. Data holds the numbers in one long
// row, laid out row by row; Shape says how to fold it back
// into a grid — [2, 3] is 2 rows of 3, [5] is a row of 5,
// [1] is one number: same box, different shape.
type Tensor struct {
	Data  []float32
	Shape []int
}

// NewTensor makes a box from a shape and its numbers. The
// count must match the shape — 2 rows of 3 is 6 numbers —
// or the program stops and says so, before it can lie later.
func NewTensor(shape []int, data []float32) *Tensor {
	count := 1
	for _, size := range shape {
		count *= size
	}
	if count != len(data) {
		panic(fmt.Sprintf("shape %v wants %d numbers, got %d", shape, count, len(data)))
	}
	return &Tensor{Data: data, Shape: shape}
}

// Add returns a new box holding the two boxes added number
// by number: first with first, second with second, and so
// on. The boxes must have the same shape — adding a row of
// 3 to a grid of 6 has no meaning, so it stops and says so.
func (t *Tensor) Add(other *Tensor) *Tensor {
	t.sameShape(other)
	out := make([]float32, len(t.Data))
	for i := range t.Data {
		out[i] = t.Data[i] + other.Data[i]
	}
	return &Tensor{Data: out, Shape: t.Shape}
}

// Mul is Add's twin: the same walk over the numbers,
// multiplying instead of adding.
func (t *Tensor) Mul(other *Tensor) *Tensor {
	t.sameShape(other)
	out := make([]float32, len(t.Data))
	for i := range t.Data {
		out[i] = t.Data[i] * other.Data[i]
	}
	return &Tensor{Data: out, Shape: t.Shape}
}

// sameShape is the one check Add and Mul share.
func (t *Tensor) sameShape(other *Tensor) {
	same := len(t.Shape) == len(other.Shape)
	for i := 0; same && i < len(t.Shape); i++ {
		same = t.Shape[i] == other.Shape[i]
	}
	if !same {
		panic(fmt.Sprintf("shapes %v and %v do not match", t.Shape, other.Shape))
	}
}

// String prints the box the way you would write the grid
// on paper: the shape first, then a row per line. fmt
// calls it on its own when a box is printed with %v or %s.
func (t *Tensor) String() string {
	if len(t.Shape) != 2 {
		return fmt.Sprintf("shape %v: %v", t.Shape, t.Data)
	}
	rows, cols := t.Shape[0], t.Shape[1]
	lines := make([]string, rows)
	for r := 0; r < rows; r++ {
		lines[r] = fmt.Sprintf("%v", t.Data[r*cols:(r+1)*cols])
	}
	return fmt.Sprintf("shape %v:\n%s", t.Shape, strings.Join(lines, "\n"))
}

func main() {
	// Two grids, 2 rows of 3, numbers listed row by row in
	// one long list, exactly as the box holds them.
	a := NewTensor([]int{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	b := NewTensor([]int{2, 3}, []float32{10, 20, 30, 40, 50, 60})

	fmt.Println("one box:")
	fmt.Println(a)
	fmt.Println("\nanother box:")
	fmt.Println(b)
	fmt.Println("\nadded, number by number:")
	fmt.Println(a.Add(b))
	fmt.Println("\nmultiplied, number by number:")
	fmt.Println(a.Mul(b))

	// Try breaking it: give b the shape [3, 2] instead and
	// run again. The same six numbers, but the box refuses
	// to add them — shape is part of what a box means.
	//
	// One more thing this box cannot do: remember. Ask it
	// which operation made it and it has no answer, so blame
	// has nowhere to travel. That memory is step 2's subject.
}

// In the real engine.
//
// This box lives at tensor/tensor.go, grown up. The extra
// machinery there is for three things: memory (every box
// remembers which operation made it, so blame can travel
// backwards — step 2 adds a first piece of that), more
// operations (matrix multiply above all), and speed (the
// same sums, run many at a time). The box itself is yours.
