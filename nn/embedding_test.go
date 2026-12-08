package nn

import (
	"math"
	"testing"

	. "github.com/golangast/gollemer-model/tensor"
)

// Embedding forward is a table lookup: each output row is the
// weight row of its token, with control tokens scaled by 0.1.
func TestEmbeddingForwardAndBackward(t *testing.T) {
	const vocab, dim = 5, 3
	ids := []float32{0, 2, 2, 4, 1, 2}
	base := [][]float32{pat(vocab*dim, 4)}
	c := coef(2*3*dim, 6)

	build := func(p [][]float32) (*Embedding, *Tensor) {
		e := NewEmbedding(vocab, dim)
		copy(e.Weight.Data, p[0])
		e.ControlTokenIDs[2] = true
		return e, tensorOf([]int{2, 3}, ids, false)
	}

	e, in := build(base)
	out, err := e.Forward(in)
	if err != nil {
		t.Fatal(err)
	}
	// Structural pin: rows copied from the table, token 2 at 0.1 scale.
	for pos, idf := range ids {
		id := int(idf)
		scale := float32(1)
		if id == 2 {
			scale = 0.1
		}
		for d := 0; d < dim; d++ {
			want := base[0][id*dim+d] * scale
			if got := out.Data[pos*dim+d]; math.Abs(float64(got-want)) > 1e-6 {
				t.Fatalf("embedding out[%d][%d]: got %v want %v", pos, d, got, want)
			}
		}
	}

	loss := func(p [][]float32) float64 {
		e2, in2 := build(p)
		o, err := e2.Forward(in2)
		if err != nil {
			t.Fatal(err)
		}
		return dotLoss(o, c)
	}
	if err := e.Backward(tensorOf(out.Shape, c, false)); err != nil {
		t.Fatal(err)
	}
	requireGrad(t, "embedding", base, loss, [][]float32{e.Weight.Grad.Data})
}

// Out-of-vocabulary IDs fall back to token 1 (UNK), or to 0 when
// the vocabulary has fewer than 2 rows. Pinned behaviour.
func TestEmbeddingOutOfVocabularyFallback(t *testing.T) {
	e := NewEmbedding(5, 2)
	copy(e.Weight.Data, pat(10, 4))
	out, err := e.Forward(tensorOf([]int{1, 2}, []float32{7, -3}, false))
	if err != nil {
		t.Fatal(err)
	}
	requireClose(t, "oov -> unk row", out.Data, []float32{
		e.Weight.Data[2], e.Weight.Data[3],
		e.Weight.Data[2], e.Weight.Data[3],
	}, 1e-6)

	tiny := NewEmbedding(1, 2)
	copy(tiny.Weight.Data, pat(2, 4))
	out2, err := tiny.Forward(tensorOf([]int{1, 1}, []float32{9}, false))
	if err != nil {
		t.Fatal(err)
	}
	requireClose(t, "oov tiny vocab -> row 0", out2.Data, tiny.Weight.Data, 1e-6)
}

// PositionalEmbedding adds the fixed sinusoidal vectors; its
// Backward passes the gradient through to the input unchanged.
func TestPositionalEmbedding(t *testing.T) {
	const dim = 3
	pe := NewPositionalEmbedding(4, dim)
	in := tensorOf([]int{1, 2, dim}, inp(2*dim, 8), true)
	out, err := pe.Forward(in)
	if err != nil {
		t.Fatal(err)
	}
	want := make([]float32, len(in.Data))
	for pos := 0; pos < 2; pos++ {
		for i := 0; i < dim; i++ {
			var v float64
			if i%2 == 0 {
				v = math.Sin(float64(pos) / math.Pow(10000, float64(i)/float64(dim)))
			} else {
				v = math.Cos(float64(pos) / math.Pow(10000, float64(i-1)/float64(dim)))
			}
			want[pos*dim+i] = in.Data[pos*dim+i] + float32(v)
		}
	}
	requireClose(t, "positional forward", out.Data, want, 1e-6)

	// Positions past MaxSequenceLength are left unchanged.
	pe2 := NewPositionalEmbedding(1, dim)
	in2 := tensorOf([]int{1, 2, dim}, inp(2*dim, 8), true)
	out2, err := pe2.Forward(in2)
	if err != nil {
		t.Fatal(err)
	}
	requireClose(t, "positional beyond max len", out2.Data[dim:], in2.Data[dim:], 0)

	// Backward is the identity on the gradient.
	g := coef(2*dim, 9)
	if err := pe.Backward(tensorOf([]int{1, 2, dim}, g, false)); err != nil {
		t.Fatal(err)
	}
	requireClose(t, "positional backward identity", in.Grad.Data, g, 0)

	// By default the position table is not a parameter.
	if n := len(pe.Parameters()); n != 0 {
		t.Fatalf("PositionalEmbedding.Parameters: got %d, want 0", n)
	}
}
