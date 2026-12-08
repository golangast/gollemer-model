package nn

import (
	"testing"

	. "github.com/golangast/gollemer-model/tensor"
)

// GCN reference: out = A · (X·W + b), computed here directly.
func gcnReference(x, adj, w, b []float32, batch, nodes, inF, outF int) []float32 {
	out := make([]float32, batch*nodes*outF)
	for bat := 0; bat < batch; bat++ {
		// lin[n][o] = sum_i x[n][i] w[i][o] + b[o]
		lin := make([]float32, nodes*outF)
		for n := 0; n < nodes; n++ {
			for o := 0; o < outF; o++ {
				s := b[o]
				for i := 0; i < inF; i++ {
					s += x[(bat*nodes+n)*inF+i] * w[i*outF+o]
				}
				lin[n*outF+o] = s
			}
		}
		for n := 0; n < nodes; n++ {
			for o := 0; o < outF; o++ {
				var s float32
				for m := 0; m < nodes; m++ {
					s += adj[(bat*nodes+n)*nodes+m] * lin[m*outF+o]
				}
				out[(bat*nodes+n)*outF+o] = s
			}
		}
	}
	return out
}

var gcnAdj = []float32{
	0.5, 0.5, 0,
	0.25, 0.5, 0.25,
	0, 0.5, 0.5,
}

// 2D path: forward against the reference, gradients against
// finite differences (weights, biases, and the node features;
// the adjacency is not a parameter).
func TestGCNLayer2D(t *testing.T) {
	base := [][]float32{pat(6, 1), pat(2, 2), inp(9, 51)}
	c := coef(6, 52)

	build := func(p [][]float32) (*GCNLayer, *Tensor, *Tensor) {
		g, err := NewGCNLayer(3, 2)
		if err != nil {
			t.Fatal(err)
		}
		copy(g.Linear.Weights.Data, p[0])
		copy(g.Linear.Biases.Data, p[1])
		return g,
			tensorOf([]int{3, 3}, p[2], true),
			tensorOf([]int{3, 3}, gcnAdj, false)
	}
	loss := func(p [][]float32) float64 {
		g, x, adj := build(p)
		out, err := g.Forward(x, adj)
		if err != nil {
			t.Fatal(err)
		}
		return dotLoss(out, c)
	}

	g, x, adj := build(base)
	out, err := g.Forward(x, adj)
	if err != nil {
		t.Fatal(err)
	}
	want := gcnReference(base[2], gcnAdj, base[0], base[1], 1, 3, 3, 2)
	requireClose(t, "gcn 2d forward", out.Data, want, 1e-5)

	if err := g.Backward(tensorOf(out.Shape, c, false)); err != nil {
		t.Fatal(err)
	}
	requireGrad(t, "gcn 2d", base, loss, [][]float32{
		g.Linear.Weights.Grad.Data, g.Linear.Biases.Grad.Data, x.Grad.Data,
	})
}

// 3D (batched) path: forward against the reference, and the
// input gradient against finite differences.
func TestGCNLayer3D(t *testing.T) {
	adj3 := append(append([]float32{}, gcnAdj...), gcnAdj...)
	base := [][]float32{pat(6, 1), pat(2, 2), inp(18, 53)}
	c := coef(12, 54)

	build := func(p [][]float32) (*GCNLayer, *Tensor, *Tensor) {
		g, err := NewGCNLayer(3, 2)
		if err != nil {
			t.Fatal(err)
		}
		copy(g.Linear.Weights.Data, p[0])
		copy(g.Linear.Biases.Data, p[1])
		return g,
			tensorOf([]int{2, 3, 3}, p[2], true),
			tensorOf([]int{2, 3, 3}, adj3, false)
	}
	loss := func(p [][]float32) float64 {
		g, x, adj := build(p)
		out, err := g.Forward(x, adj)
		if err != nil {
			t.Fatal(err)
		}
		return dotLoss(out, c)
	}

	g, x, adj := build(base)
	out, err := g.Forward(x, adj)
	if err != nil {
		t.Fatal(err)
	}
	want := gcnReference(base[2], adj3, base[0], base[1], 2, 3, 3, 2)
	requireClose(t, "gcn 3d forward", out.Data, want, 1e-5)

	if err := g.Backward(tensorOf(out.Shape, c, false)); err != nil {
		t.Fatal(err)
	}
	requireGrad(t, "gcn 3d", base, loss, [][]float32{
		g.Linear.Weights.Grad.Data, g.Linear.Biases.Grad.Data, x.Grad.Data,
	})
}
