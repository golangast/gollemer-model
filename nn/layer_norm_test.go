package nn

import (
	"math"
	"testing"

	. "github.com/golangast/gollemer-model/tensor"
)

// referenceNorm computes layer normalization the textbook way:
// per row over the last dimension, biased variance, then
// gamma * xhat + beta. Both norm layers in this package are
// pinned against it.
func referenceNorm(data []float32, rows, dim int, gamma, beta []float32, eps float32) []float32 {
	out := make([]float32, len(data))
	for r := 0; r < rows; r++ {
		row := data[r*dim : (r+1)*dim]
		var mean float32
		for _, v := range row {
			mean += v
		}
		mean /= float32(dim)
		var variance float32
		for _, v := range row {
			d := v - mean
			variance += d * d
		}
		variance /= float32(dim)
		inv := float32(1 / math.Sqrt(float64(variance+eps)))
		for j := 0; j < dim; j++ {
			out[r*dim+j] = gamma[j]*(row[j]-mean)*inv + beta[j]
		}
	}
	return out
}

func TestLayerNormForwardAndBackward(t *testing.T) {
	const dim = 4
	base := [][]float32{pat(dim, 1), pat(dim, 2), inp(2*dim, 3)}
	c := coef(2*dim, 4)

	build := func(p [][]float32) (*LayerNorm, *Tensor) {
		ln := NewLayerNorm(dim)
		copy(ln.Gamma.Data, p[0])
		copy(ln.Beta.Data, p[1])
		return ln, tensorOf([]int{2, dim}, p[2], true)
	}
	ln, in := build(base)
	out, err := ln.Forward(in)
	if err != nil {
		t.Fatal(err)
	}
	want := referenceNorm(base[2], 2, dim, base[0], base[1], 1e-5)
	requireClose(t, "layernorm forward", out.Data, want, 1e-5)

	loss := func(p [][]float32) float64 {
		l2, in2 := build(p)
		o, err := l2.Forward(in2)
		if err != nil {
			t.Fatal(err)
		}
		return dotLoss(o, c)
	}
	if err := ln.Backward(tensorOf(out.Shape, c, false)); err != nil {
		t.Fatal(err)
	}
	requireGrad(t, "layernorm", base, loss, [][]float32{ln.Gamma.Grad.Data, ln.Beta.Grad.Data, in.Grad.Data})
}

func TestLayerNormalizationForwardAndBackward(t *testing.T) {
	const dim = 4
	base := [][]float32{pat(dim, 1), pat(dim, 2), inp(2*dim, 3)}
	c := coef(2*dim, 4)

	build := func(p [][]float32) (*LayerNormalization, *Tensor) {
		ln := NewLayerNormalization(dim)
		copy(ln.Gamma.Data, p[0])
		copy(ln.Beta.Data, p[1])
		return ln, tensorOf([]int{2, dim}, p[2], true)
	}
	ln, in := build(base)
	out, err := ln.Forward(in)
	if err != nil {
		t.Fatal(err)
	}
	want := referenceNorm(base[2], 2, dim, base[0], base[1], 1e-5)
	requireClose(t, "layernormalization forward", out.Data, want, 1e-5)

	loss := func(p [][]float32) float64 {
		l2, in2 := build(p)
		o, err := l2.Forward(in2)
		if err != nil {
			t.Fatal(err)
		}
		return dotLoss(o, c)
	}
	if err := ln.Backward(tensorOf(out.Shape, c, false)); err != nil {
		t.Fatal(err)
	}
	requireGrad(t, "layernormalization", base, loss, [][]float32{ln.Gamma.Grad.Data, ln.Beta.Grad.Data, in.Grad.Data})
}

// Finding (pinned, not fixed): LayerNormalization.Forward calls
// input.ToCPU() and scans input.Data for NaN BEFORE its nil
// check, so a nil input panics instead of returning the
// "input tensor is nil" error the code intends.
func TestLayerNormalizationNilInputPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("LayerNormalization.Forward(nil) did not panic; the nil-check ordering changed")
		}
	}()
	ln := NewLayerNormalization(4)
	_, _ = ln.Forward(nil)
}
