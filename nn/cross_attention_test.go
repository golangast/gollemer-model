package nn

import (
	"testing"

	. "github.com/golangast/gollemer-model/tensor"
)

// Recorded from the unmodified code (2026-12-07):
// MultiHeadCrossAttention(4, 4, 4, 2, 2), projections filled
// with pat seeds 1..8, query inp(8, 11) at [1,2,4], key
// inp(12, 12) and value inp(12, 13) at [1,3,4].
var pinMHCAOut = []float32{0.11424222, 0.10020858, -0.017158799, -0.031192437, 0.114413284, 0.10042538, -0.017690018, -0.03167792}
var pinMHCAWeights = []float32{0.34798583, 0.31702182, 0.3349924, 0.3542826, 0.31028914, 0.33542824, 0.3338747, 0.34166786, 0.32445744, 0.33340418, 0.3473598, 0.31923598}

// base slices: 8 projection slices, then query, key, value data.
func mhcaBase() [][]float32 {
	return [][]float32{
		pat(16, 1), pat(4, 2), pat(16, 3), pat(4, 4),
		pat(16, 5), pat(4, 6), pat(16, 7), pat(4, 8),
		inp(8, 11), inp(12, 12), inp(12, 13),
	}
}

func buildMHCA(p [][]float32) (*MultiHeadCrossAttention, *Tensor, *Tensor, *Tensor) {
	m, err := NewMultiHeadCrossAttention(4, 4, 4, 2, 2)
	if err != nil {
		panic(err)
	}
	lins := []*Linear{m.QueryLinear, m.KeyLinear, m.ValueLinear, m.OutputLinear}
	for i, l := range lins {
		copy(l.Weights.Data, p[2*i])
		copy(l.Biases.Data, p[2*i+1])
	}
	return m,
		tensorOf([]int{1, 2, 4}, p[8], true),
		tensorOf([]int{1, 3, 4}, p[9], true),
		tensorOf([]int{1, 3, 4}, p[10], true)
}

func TestMultiHeadCrossAttentionForwardPin(t *testing.T) {
	m, q, k, v := buildMHCA(mhcaBase())
	out, err := m.Forward(q, k, v)
	if err != nil {
		t.Fatal(err)
	}
	requireClose(t, "mhca output", out.Data, pinMHCAOut, 1e-5)
	requireClose(t, "mhca attention weights", m.GetAttentionWeights().Data, pinMHCAWeights, 1e-5)
}

// Parameter gradients agree with finite differences.
func TestMultiHeadCrossAttentionParamGradCheck(t *testing.T) {
	base := mhcaBase()
	c := coef(8, 9)
	loss := func(p [][]float32) float64 {
		m, q, k, v := buildMHCA(p)
		out, err := m.Forward(q, k, v)
		if err != nil {
			t.Fatal(err)
		}
		return dotLoss(out, c)
	}
	m, q, k, v := buildMHCA(base)
	out, err := m.Forward(q, k, v)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Backward(tensorOf(out.Shape, c, false)); err != nil {
		t.Fatal(err)
	}
	analytic := [][]float32{
		m.QueryLinear.Weights.Grad.Data, m.QueryLinear.Biases.Grad.Data,
		m.KeyLinear.Weights.Grad.Data, m.KeyLinear.Biases.Grad.Data,
		m.ValueLinear.Weights.Grad.Data, m.ValueLinear.Biases.Grad.Data,
		m.OutputLinear.Weights.Grad.Data, m.OutputLinear.Biases.Grad.Data,
	}
	// Only the parameter slices are gradient-checked here; the
	// input gradients get their own test below.
	requireGrad(t, "mhca params", base[:8], func(p [][]float32) float64 {
		full := cloneSlices(base)
		copy(full[:8], p)
		return loss(full)
	}, analytic)
}

// The gradients Backward leaves on the query, key and value
// inputs, checked against finite differences. (Finding,
// fixed 2026-12-07: these used to be exactly TWICE the true
// gradient — Backward let each projection's Linear.Backward
// accumulate dInput into the input tensor's Grad, then the
// propagation step added the same tensor's Grad onto itself.
// propagateInputGrad now skips the copy when the projection's
// input is the very tensor it would copy into.)
func TestMultiHeadCrossAttentionInputGradCheck(t *testing.T) {
	base := mhcaBase()
	c := coef(8, 9)
	loss := func(p [][]float32) float64 {
		m, q, k, v := buildMHCA(p)
		out, err := m.Forward(q, k, v)
		if err != nil {
			t.Fatal(err)
		}
		return dotLoss(out, c)
	}
	m, q, k, v := buildMHCA(base)
	out, err := m.Forward(q, k, v)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Backward(tensorOf(out.Shape, c, false)); err != nil {
		t.Fatal(err)
	}
	analytic := [][]float32{
		m.QueryLinear.Weights.Grad.Data, m.QueryLinear.Biases.Grad.Data,
		m.KeyLinear.Weights.Grad.Data, m.KeyLinear.Biases.Grad.Data,
		m.ValueLinear.Weights.Grad.Data, m.ValueLinear.Biases.Grad.Data,
		m.OutputLinear.Weights.Grad.Data, m.OutputLinear.Biases.Grad.Data,
		q.Grad.Data, k.Grad.Data, v.Grad.Data,
	}
	requireGradSlices(t, "mhca inputs", base, loss, analytic, []int{8, 9, 10})
}
