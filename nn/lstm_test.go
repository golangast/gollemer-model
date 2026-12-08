package nn

import (
	"testing"

	. "github.com/golangast/gollemer-model/tensor"
)

// Recorded from the unmodified code (2026-12-07): input 3,
// hidden 2, gate weights pat seeds 1..8 (Wf..Wo, Bf..Bo).
var pinCellHt = []float32{-0.18702008, -0.20062411, -0.0035831507, 0.020449266}
var pinCellCt = []float32{-0.35350716, -0.32258353, -0.0070397183, 0.055899814}
var pinLSTM3DOut = []float32{-0.30224133, -0.27082342, -0.2978461, -0.2514922, -0.24585226, -0.20624463}
var pinLSTM3DCell = []float32{-0.4953574, -0.47352016}

// cellBase slices: Wf Wi Wc Wo Bf Bi Bc Bo, then input,
// prevHidden, prevCell for the batch-2 single-step scenario.
func cellBase() [][]float32 {
	return [][]float32{
		pat(10, 1), pat(10, 2), pat(10, 3), pat(10, 4),
		pat(2, 5), pat(2, 6), pat(2, 7), pat(2, 8),
		inp(6, 21), inp(4, 22), inp(4, 23),
	}
}

func fillCell(c *LSTMCell, p [][]float32) {
	copy(c.Wf.Data, p[0])
	copy(c.Wi.Data, p[1])
	copy(c.Wc.Data, p[2])
	copy(c.Wo.Data, p[3])
	copy(c.Bf.Data, p[4])
	copy(c.Bi.Data, p[5])
	copy(c.Bc.Data, p[6])
	copy(c.Bo.Data, p[7])
}

func cellGrads(c *LSTMCell) [][]float32 {
	return [][]float32{
		c.Wf.Grad.Data, c.Wi.Grad.Data, c.Wc.Grad.Data, c.Wo.Grad.Data,
		c.Bf.Grad.Data, c.Bi.Grad.Data, c.Bc.Grad.Data, c.Bo.Grad.Data,
	}
}

func TestLSTMCellForwardPinAndGradCheck(t *testing.T) {
	base := cellBase()
	ch, cc := coef(4, 31), coef(4, 32)

	build := func(p [][]float32) (*LSTMCell, *Tensor, *Tensor, *Tensor) {
		cell, err := NewLSTMCell(3, 2)
		if err != nil {
			t.Fatal(err)
		}
		fillCell(cell, p)
		return cell,
			tensorOf([]int{2, 3}, p[8], true),
			tensorOf([]int{2, 2}, p[9], true),
			tensorOf([]int{2, 2}, p[10], true)
	}
	loss := func(p [][]float32) float64 {
		cell, x, ph, pc := build(p)
		ht, ct, err := cell.Forward(x, ph, pc)
		if err != nil {
			t.Fatal(err)
		}
		return dotLoss(ht, ch) + dotLoss(ct, cc)
	}

	cell, x, ph, pc := build(base)
	ht, ct, err := cell.Forward(x, ph, pc)
	if err != nil {
		t.Fatal(err)
	}
	requireClose(t, "lstmcell ht", ht.Data, pinCellHt, 1e-5)
	requireClose(t, "lstmcell ct", ct.Data, pinCellCt, 1e-5)

	if err := cell.Backward(tensorOf([]int{2, 2}, ch, false), tensorOf([]int{2, 2}, cc, false)); err != nil {
		t.Fatal(err)
	}
	analytic := append(cellGrads(cell), x.Grad.Data, ph.Grad.Data, pc.Grad.Data)

	// Every slice is gradient-checked, the candidate gate's
	// included. (Finding, fixed 2026-12-07: Backward used to
	// compute gradCct * (1 - tanh(cct)^2) — OneMinusSquareTanh
	// applies tanh to its argument — but c.cct is ALREADY the
	// tanh output, so Bc[0] came out ~6% high. The factor is
	// now (1 - cct^2), as it should be.)
	requireGrad(t, "lstmcell", base, loss, analytic)
}

// Single-step (2D) LSTM with one layer must reproduce the bare
// cell exactly, and its Backward must produce matching
// gradients for weights and all three inputs.
func TestLSTMSingleStep(t *testing.T) {
	base := cellBase()
	ch, cc := coef(4, 31), coef(4, 32)

	build := func(p [][]float32) (*LSTM, *Tensor, *Tensor, *Tensor) {
		l, err := NewLSTM(3, 2, 1)
		if err != nil {
			t.Fatal(err)
		}
		fillCell(l.Cells[0][0], p)
		return l,
			tensorOf([]int{2, 3}, p[8], true),
			tensorOf([]int{2, 2}, p[9], true),
			tensorOf([]int{2, 2}, p[10], true)
	}
	loss := func(p [][]float32) float64 {
		l, x, h0, c0 := build(p)
		out, fc, err := l.Forward(x, h0, c0)
		if err != nil {
			t.Fatal(err)
		}
		return dotLoss(out, ch) + dotLoss(fc, cc)
	}

	l, x, h0, c0 := build(base)
	out, fc, err := l.Forward(x, h0, c0)
	if err != nil {
		t.Fatal(err)
	}
	requireClose(t, "lstm 2d out == cell ht", out.Data, pinCellHt, 1e-5)
	requireClose(t, "lstm 2d cell == cell ct", fc.Data, pinCellCt, 1e-5)

	if err := l.Backward(tensorOf([]int{2, 2}, ch, false), tensorOf([]int{2, 2}, cc, false)); err != nil {
		t.Fatal(err)
	}
	analytic := append(cellGrads(l.Cells[0][0]),
		l.GetSingleStepInputGrad().Data,
		l.GetSingleStepPrevHiddenGrad().Data,
		l.GetSingleStepPrevCellGrad().Data)
	// The single-step path calls LSTMCell.Backward directly,
	// so the full check from the bare-cell test applies here
	// too — and the two paths agree exactly.
	requireGrad(t, "lstm 2d", base, loss, analytic)
}

// Sequence (3D) LSTM: forward pin, and a BPTT gradient check
// over the shared cell weights and the sequence input. BPTT
// calls the same LSTMCell.Backward.
func TestLSTMSequence(t *testing.T) {
	// Slices: 8 cell-param slices, then seq input [1,3,3],
	// h0 [1,2], c0 [1,2].
	base := [][]float32{
		pat(10, 1), pat(10, 2), pat(10, 3), pat(10, 4),
		pat(2, 5), pat(2, 6), pat(2, 7), pat(2, 8),
		inp(9, 24), inp(2, 25), inp(2, 26),
	}
	ch, cc := coef(6, 33), coef(2, 34)

	build := func(p [][]float32) (*LSTM, *Tensor, *Tensor, *Tensor) {
		l, err := NewLSTM(3, 2, 1)
		if err != nil {
			t.Fatal(err)
		}
		fillCell(l.Cells[0][0], p)
		return l,
			tensorOf([]int{1, 3, 3}, p[8], true),
			tensorOf([]int{1, 2}, p[9], true),
			tensorOf([]int{1, 2}, p[10], true)
	}
	loss := func(p [][]float32) float64 {
		l, x, h0, c0 := build(p)
		out, fc, err := l.Forward(x, h0, c0)
		if err != nil {
			t.Fatal(err)
		}
		return dotLoss(out, ch) + dotLoss(fc, cc)
	}

	l, x, h0, c0 := build(base)
	out, fc, err := l.Forward(x, h0, c0)
	if err != nil {
		t.Fatal(err)
	}
	requireClose(t, "lstm 3d out", out.Data, pinLSTM3DOut, 1e-5)
	requireClose(t, "lstm 3d final cell", fc.Data, pinLSTM3DCell, 1e-5)

	if err := l.Backward(tensorOf([]int{1, 3, 2}, ch, false), tensorOf([]int{1, 2}, cc, false)); err != nil {
		t.Fatal(err)
	}
	analytic := append(cellGrads(l.Cells[0][0]),
		l.GetInputGrad().Data,
		l.GetPrevHiddenGrad().Data,
		l.GetPrevCellGrad().Data)
	requireGrad(t, "lstm 3d (bptt)", base, loss, analytic)
}
