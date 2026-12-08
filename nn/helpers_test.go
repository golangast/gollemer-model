package nn

// Characterization-test helpers.
//
// The tests in this package pin what the code does TODAY — outputs
// and gradients recorded from, or checked against, the unmodified
// implementation, quirks included. They exist so a future
// simplification of package nn can prove it changed nothing.
//
// Everything here is deterministic: layer constructors draw random
// weights from the global rand source (seeded from the clock in
// embedding.go's init), so every test overwrites all weight data
// with the fixed patterns below immediately after construction.

import (
	"math"
	"testing"

	. "github.com/golangast/gollemer-model/tensor"
)

// pat fills weight data with a fixed pattern in [-0.405, 0.405].
// The same function generated the recorded pins in this package.
func pat(n, seed int) []float32 {
	d := make([]float32, n)
	for i := range d {
		d[i] = float32((i*37+seed*11)%19-9) * 0.045
	}
	return d
}

// inp fills input/activation data with a fixed pattern in
// [-0.66, 0.66].
func inp(n, seed int) []float32 {
	d := make([]float32, n)
	for i := range d {
		d[i] = float32((i*53+seed*7)%13-6) * 0.11
	}
	return d
}

// coef fills loss-coefficient data (the fixed "upstream gradient"
// a test feeds to Backward, and the weights of the scalar loss
// used for finite differences).
func coef(n, seed int) []float32 {
	d := make([]float32, n)
	for i := range d {
		d[i] = float32((i*29+seed*13)%11-5) * 0.09
	}
	return d
}

// tensorOf builds a tensor with a copy of data.
func tensorOf(shape []int, data []float32, grad bool) *Tensor {
	d := make([]float32, len(data))
	copy(d, data)
	return NewTensor(shape, d, grad)
}

// setLinear overwrites a Linear's weights and biases with the
// patterns identified by seeds ws and bs.
func setLinear(l *Linear, ws, bs int) {
	copy(l.Weights.Data, pat(len(l.Weights.Data), ws))
	if l.Biases != nil {
		copy(l.Biases.Data, pat(len(l.Biases.Data), bs))
	}
}

// requireClose fails the test when got and want differ by more
// than tol, absolutely or relatively.
func requireClose(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length %d, want %d", name, len(got), len(want))
	}
	for i := range got {
		diff := math.Abs(float64(got[i] - want[i]))
		scale := math.Max(1, math.Abs(float64(want[i])))
		if diff > tol*scale {
			t.Fatalf("%s[%d]: got %v, want %v (diff %g > %g)", name, i, got[i], want[i], diff, tol*scale)
		}
	}
}

// requireGrad checks analytic gradients against central finite
// differences of loss. base holds every differentiable slice
// (parameters and inputs, flattened); loss rebuilds the layer
// from a perturbed copy of base and returns the scalar loss;
// analytic[i] must be the gradient the layer's Backward produced
// for base[i].
//
// Tolerance: eps = 0.01 central differences on float32 data are
// accurate to roughly 1e-3 absolute here; the check allows
// 5e-3 + 2% of the numeric value. Anything beyond that is a real
// disagreement between Backward and Forward, not noise.
func requireGrad(t *testing.T, name string, base [][]float32, loss func(p [][]float32) float64, analytic [][]float32) {
	t.Helper()
	const eps = 0.01
	if len(analytic) != len(base) {
		t.Fatalf("%s: analytic has %d slices, base has %d", name, len(analytic), len(base))
	}
	for i := range base {
		if len(analytic[i]) != len(base[i]) {
			t.Fatalf("%s: slice %d: analytic length %d, base length %d", name, i, len(analytic[i]), len(base[i]))
		}
		for j := range base[i] {
			plus := cloneSlices(base)
			plus[i][j] += eps
			minus := cloneSlices(base)
			minus[i][j] -= eps
			numeric := (loss(plus) - loss(minus)) / (2 * eps)
			got := float64(analytic[i][j])
			if diff := math.Abs(got - numeric); diff > 5e-3+0.02*math.Abs(numeric) {
				t.Errorf("%s: slice %d elem %d: analytic grad %v, finite-difference %v", name, i, j, got, numeric)
			}
		}
	}
}

// requireGradSlices is requireGrad restricted to the named
// slice indices — used where part of a layer's Backward is
// pinned instead of checked (see the LSTMCell candidate-gate
// finding in lstm_test.go).
func requireGradSlices(t *testing.T, name string, base [][]float32, loss func(p [][]float32) float64, analytic [][]float32, idxs []int) {
	t.Helper()
	sub := make([][]float32, len(idxs))
	subA := make([][]float32, len(idxs))
	for k, i := range idxs {
		sub[k] = base[i]
		subA[k] = analytic[i]
	}
	requireGrad(t, name, sub, func(p [][]float32) float64 {
		full := cloneSlices(base)
		for k, i := range idxs {
			full[i] = p[k]
		}
		return loss(full)
	}, subA)
}

func cloneSlices(s [][]float32) [][]float32 {
	out := make([][]float32, len(s))
	for i := range s {
		out[i] = make([]float32, len(s[i]))
		copy(out[i], s[i])
	}
	return out
}

// dotLoss is the scalar loss most checks use: sum(out * c).
func dotLoss(out *Tensor, c []float32) float64 {
	s := 0.0
	for i, v := range out.Data {
		s += float64(v) * float64(c[i])
	}
	return s
}
