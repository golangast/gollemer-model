package nn

import (
	"testing"

	. "github.com/golangast/gollemer-model/tensor"
)

// Recorded from the unmodified code (2026-12-07): MoE hidden 4,
// 3 experts, topK 2, expertDim 3; router pat seeds 1/2, expert e
// Fc1 seeds 10+4e/11+4e, Fc2 seeds 12+4e/13+4e; input
// inp(12, 31) at [1,3,4].
var pinMoEY = []float32{0.07421138, 0.019440621, 0.101577386, 0.046806626, -0.09701413, -0.16522428, -0.21425831, -0.28246856, 0.08294614, 0.040337402, 0.07435086, 0.03174212}
var pinMoEAux = float32(2.0126853)
var pinMoEIdx = []int{0, 1, 2, 1, 0, 1}
var pinMoEGates = []float32{0.5334748, 0.46652517, 0.51102316, 0.48897678, 0.50877416, 0.4912259}
var pinMoEUsage = []float32{0.6666667, 1, 0.33333334}

// moeBase slices: router W/B, then per expert Fc1 W/B, Fc2 W/B,
// then the input.
func moeBase() [][]float32 {
	base := [][]float32{pat(12, 1), pat(3, 2)}
	for e := 0; e < 3; e++ {
		base = append(base,
			pat(12, 10+e*4), pat(3, 11+e*4),
			pat(12, 12+e*4), pat(4, 13+e*4))
	}
	return append(base, inp(12, 31))
}

func buildMoE(p [][]float32) (*MoE, *Tensor) {
	m, err := NewMoE(4, 3, 2, 3)
	if err != nil {
		panic(err)
	}
	copy(m.Router.Weights.Data, p[0])
	copy(m.Router.Biases.Data, p[1])
	for e, ex := range m.Experts {
		copy(ex.Fc1.Weights.Data, p[2+e*4])
		copy(ex.Fc1.Biases.Data, p[3+e*4])
		copy(ex.Fc2.Weights.Data, p[4+e*4])
		copy(ex.Fc2.Biases.Data, p[5+e*4])
	}
	return m, tensorOf([]int{1, 3, 4}, p[14], true)
}

func TestMoEForwardPin(t *testing.T) {
	m, x := buildMoE(moeBase())
	y, aux, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	requireClose(t, "moe y", y.Data, pinMoEY, 1e-5)
	requireClose(t, "moe aux", []float32{aux}, []float32{pinMoEAux}, 1e-5)
	idx, gates := m.LastRouting()
	if len(idx) != len(pinMoEIdx) {
		t.Fatalf("moe routing idx length %d, want %d", len(idx), len(pinMoEIdx))
	}
	for i := range idx {
		if idx[i] != pinMoEIdx[i] {
			t.Fatalf("moe routing idx[%d]: got %d, want %d", i, idx[i], pinMoEIdx[i])
		}
	}
	requireClose(t, "moe gates", gates, pinMoEGates, 1e-5)
	requireClose(t, "moe usage", m.ExpertUsage(), pinMoEUsage, 1e-5)
}

// Gradient check over every parameter and the input, with the
// auxiliary load-balancing loss included at auxCoeff 0.01 —
// the same coefficient shape the seq2seq trainer uses.
func TestMoEBackwardGradCheck(t *testing.T) {
	base := moeBase()
	c := coef(12, 41)
	const auxCoeff = 0.01

	loss := func(p [][]float32) float64 {
		m, x := buildMoE(p)
		y, aux, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		return dotLoss(y, c) + float64(auxCoeff)*float64(aux)
	}
	m, x := buildMoE(base)
	y, _, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	dX, err := m.Backward(tensorOf(y.Shape, c, false), auxCoeff)
	if err != nil {
		t.Fatal(err)
	}
	analytic := [][]float32{m.Router.Weights.Grad.Data, m.Router.Biases.Grad.Data}
	for _, ex := range m.Experts {
		analytic = append(analytic,
			ex.Fc1.Weights.Grad.Data, ex.Fc1.Biases.Grad.Data,
			ex.Fc2.Weights.Grad.Data, ex.Fc2.Biases.Grad.Data)
	}
	analytic = append(analytic, dX.Data)
	requireGrad(t, "moe", base, loss, analytic)
}
