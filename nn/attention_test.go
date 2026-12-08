package nn

import (
	"testing"

	. "github.com/golangast/gollemer-model/tensor"
)

// Recorded from the unmodified code (see pin-gen run,
// 2026-12-07): MultiHeadAttention(4, 2, 2), projections filled
// with pat seeds 1..8, input inp(12, 7) at [1,3,4].
var pinMHAOut = []float32{0.12213783, 0.08535798, 0.04003042, 0.0032505663, 0.11909153, 0.082001686, 0.05241152, 0.015321674, 0.119421974, 0.08190063, 0.05280911, 0.015287765}
var pinMHAWeights = []float32{0.27047816, 0.3407391, 0.3887827, 0.3104414, 0.33714303, 0.3524156, 0.3125397, 0.33630762, 0.35115272, 0.38577145, 0.29020762, 0.32402092, 0.34289446, 0.32359758, 0.33350793, 0.35387295, 0.31671387, 0.32941315}

func buildMHA(p [][]float32) (*MultiHeadAttention, *Tensor) {
	mha, err := NewMultiHeadAttention(4, 2, 2)
	if err != nil {
		panic(err)
	}
	lins := []*Linear{mha.QueryLinear, mha.KeyLinear, mha.ValueLinear, mha.OutputLinear}
	for i, l := range lins {
		copy(l.Weights.Data, p[2*i])
		copy(l.Biases.Data, p[2*i+1])
	}
	return mha, tensorOf([]int{1, 3, 4}, p[8], true)
}

func mhaBase() [][]float32 {
	return [][]float32{
		pat(16, 1), pat(4, 2), pat(16, 3), pat(4, 4),
		pat(16, 5), pat(4, 6), pat(16, 7), pat(4, 8),
		inp(12, 7),
	}
}

func TestMultiHeadAttentionForwardPin(t *testing.T) {
	mha, in := buildMHA(mhaBase())
	out, err := mha.Forward(in)
	if err != nil {
		t.Fatal(err)
	}
	requireClose(t, "mha output", out.Data, pinMHAOut, 1e-5)
	requireClose(t, "mha attention weights", mha.GetAttentionWeights().Data, pinMHAWeights, 1e-5)
	if n := len(mha.Parameters()); n != 8 {
		t.Fatalf("mha Parameters: got %d, want 8", n)
	}
}

func TestMultiHeadAttentionBackwardGradCheck(t *testing.T) {
	base := mhaBase()
	c := coef(12, 9)
	loss := func(p [][]float32) float64 {
		mha, in := buildMHA(p)
		out, err := mha.Forward(in)
		if err != nil {
			t.Fatal(err)
		}
		return dotLoss(out, c)
	}
	mha, in := buildMHA(base)
	out, err := mha.Forward(in)
	if err != nil {
		t.Fatal(err)
	}
	if err := mha.Backward(tensorOf(out.Shape, c, false)); err != nil {
		t.Fatal(err)
	}
	analytic := [][]float32{
		mha.QueryLinear.Weights.Grad.Data, mha.QueryLinear.Biases.Grad.Data,
		mha.KeyLinear.Weights.Grad.Data, mha.KeyLinear.Biases.Grad.Data,
		mha.ValueLinear.Weights.Grad.Data, mha.ValueLinear.Biases.Grad.Data,
		mha.OutputLinear.Weights.Grad.Data, mha.OutputLinear.Biases.Grad.Data,
		in.Grad.Data,
	}
	requireGrad(t, "mha", base, loss, analytic)
}
