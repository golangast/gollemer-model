package nn

import (
	"testing"

	. "github.com/golangast/gollemer-model/tensor"
)

// Linear forward, checked against a reference matmul computed
// here, for both the 2D and 3D input paths.
func TestLinearForwardReference(t *testing.T) {
	for _, shape := range [][]int{{2, 3}, {2, 2, 3}} {
		l, err := NewLinear(3, 2)
		if err != nil {
			t.Fatal(err)
		}
		setLinear(l, 1, 2)
		n := 1
		for _, d := range shape {
			n *= d
		}
		in := tensorOf(shape, inp(n, 3), true)
		out, err := l.Forward(in)
		if err != nil {
			t.Fatal(err)
		}
		// Reference: rows of the flattened input times Weights, plus bias.
		rows := n / 3
		want := make([]float32, rows*2)
		for r := 0; r < rows; r++ {
			for o := 0; o < 2; o++ {
				s := l.Biases.Data[o]
				for i := 0; i < 3; i++ {
					s += in.Data[r*3+i] * l.Weights.Data[i*2+o]
				}
				want[r*2+o] = s
			}
		}
		requireClose(t, "linear forward", out.Data, want, 1e-5)
	}
}

// Linear gradients (weights, biases, input) against finite
// differences, 2D and 3D paths.
func TestLinearBackwardGradCheck(t *testing.T) {
	for _, shape := range [][]int{{2, 3}, {2, 2, 3}} {
		n := 1
		for _, d := range shape {
			n *= d
		}
		outN := n / 3 * 2
		c := coef(outN, 5)
		base := [][]float32{pat(6, 1), pat(2, 2), inp(n, 3)}

		build := func(p [][]float32) (*Linear, *Tensor) {
			l, err := NewLinear(3, 2)
			if err != nil {
				t.Fatal(err)
			}
			copy(l.Weights.Data, p[0])
			copy(l.Biases.Data, p[1])
			return l, tensorOf(shape, p[2], true)
		}
		loss := func(p [][]float32) float64 {
			l, in := build(p)
			out, err := l.Forward(in)
			if err != nil {
				t.Fatal(err)
			}
			return dotLoss(out, c)
		}
		l, in := build(base)
		out, err := l.Forward(in)
		if err != nil {
			t.Fatal(err)
		}
		if err := l.Backward(tensorOf(out.Shape, c, false)); err != nil {
			t.Fatal(err)
		}
		requireGrad(t, "linear", base, loss, [][]float32{l.Weights.Grad.Data, l.Biases.Grad.Data, in.Grad.Data})
	}
}
