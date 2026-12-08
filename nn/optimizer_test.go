package nn

import (
	"math"
	"testing"

	. "github.com/golangast/gollemer-model/tensor"
)

// adamReference computes AdamW updates in float64 for a plain
// parameter (no router, no timid mask), mirroring the documented
// defaults of NewOptimizer: beta1 0.9, beta2 0.999, eps 1e-8,
// Lambda (decoupled weight decay) 0.001.
func adamReference(p, g []float32, lr float64, steps int) []float32 {
	m := make([]float64, len(p))
	v := make([]float64, len(p))
	out := make([]float64, len(p))
	for i := range p {
		out[i] = float64(p[i])
	}
	for t := 1; t <= steps; t++ {
		b1t := 1 - math.Pow(0.9, float64(t))
		b2t := 1 - math.Pow(0.999, float64(t))
		for i := range p {
			gi := float64(g[i])
			m[i] = 0.9*m[i] + 0.1*gi
			v[i] = 0.999*v[i] + 0.001*gi*gi
			mHat := m[i] / b1t
			vHat := v[i] / b2t
			update := mHat/(math.Sqrt(vHat)+1e-8) + 0.001*out[i]
			out[i] -= lr * update
		}
	}
	res := make([]float32, len(p))
	for i := range out {
		res[i] = float32(out[i])
	}
	return res
}

func gradParam(shape []int, data, grad []float32) *Tensor {
	p := tensorOf(shape, data, true)
	p.Grad = tensorOf(shape, grad, false)
	return p
}

func TestAdamStepMatchesReference(t *testing.T) {
	p1 := gradParam([]int{3}, pat(3, 61), coef(3, 62))
	p2 := gradParam([]int{2, 2}, pat(4, 63), coef(4, 64))
	orig1 := append([]float32{}, p1.Data...)
	orig2 := append([]float32{}, p2.Data...)
	g1 := append([]float32{}, p1.Grad.Data...)
	g2 := append([]float32{}, p2.Grad.Data...)

	opt := NewOptimizer([]*Tensor{p1, p2}, 0.01, 0)
	// Pinned quirk: Adam.WarmupSteps exists (and GetProfile
	// hands out warmup values), but Step never reads it — the
	// full learning rate applies from step 1. Setting it here
	// must not change the updates.
	opt.(*Adam).WarmupSteps = 1000

	opt.Step()
	requireClose(t, "adam step 1 p1", p1.Data, adamReference(orig1, g1, 0.01, 1), 1e-5)
	requireClose(t, "adam step 1 p2", p2.Data, adamReference(orig2, g2, 0.01, 1), 1e-5)

	opt.Step()
	requireClose(t, "adam step 2 p1", p1.Data, adamReference(orig1, g1, 0.01, 2), 1e-5)
	requireClose(t, "adam step 2 p2", p2.Data, adamReference(orig2, g2, 0.01, 2), 1e-5)

	if got := opt.GetLearningRate(); got != 0.01 {
		t.Fatalf("GetLearningRate: got %v, want 0.01", got)
	}
	opt.SetLearningRate(0.02)
	if got := opt.GetLearningRate(); got != 0.02 {
		t.Fatalf("after SetLearningRate: got %v, want 0.02", got)
	}
	// SetLearningRate also rescales the router rate to 15x.
	if got := opt.(*Adam).GetRouterLR(); math.Abs(float64(got-0.3)) > 1e-6 {
		t.Fatalf("router LR: got %v, want 0.3 (15 x 0.02)", got)
	}
}

func TestAdamSnapshotRestoreEquivalence(t *testing.T) {
	mk := func() (*Tensor, Optimizer) {
		p := gradParam([]int{3}, pat(3, 61), coef(3, 62))
		return p, NewOptimizer([]*Tensor{p}, 0.01, 0)
	}
	pa, oa := mk()
	pb, ob := mk()

	oa.Step()
	oa.Step()

	ob.Step()
	state := ob.(*Adam).SnapshotState()
	if state.T != 1 {
		t.Fatalf("snapshot T: got %d, want 1", state.T)
	}
	pc, oc := mk()
	copy(pc.Data, pb.Data) // pc starts where pb was after one step
	if err := oc.(*Adam).RestoreState(state); err != nil {
		t.Fatal(err)
	}
	oc.Step()
	requireClose(t, "restored adam == continuous adam", pc.Data, pa.Data, 1e-6)

	// Snapshot/Restore of the parameters themselves.
	snap := oa.(*Adam).SnapshotParameters()
	pc2, _ := mk()
	oa.(*Adam).RestoreParameters(snap)
	requireClose(t, "parameter snapshot round-trip", pa.Data, snap[pa], 0)
	_ = pc2
}

func TestAdamRestoreStateMismatch(t *testing.T) {
	p := gradParam([]int{3}, pat(3, 61), coef(3, 62))
	opt := NewOptimizer([]*Tensor{p}, 0.01, 0).(*Adam)
	bad := &OptimizerState{T: 0, MData: [][]float32{}, VData: [][]float32{}}
	if err := opt.RestoreState(bad); err == nil {
		t.Fatal("RestoreState with wrong param count: got nil error")
	}
	if err := opt.RestoreState(nil); err == nil {
		t.Fatal("RestoreState(nil): got nil error")
	}
}

func TestAdamRouterClamp(t *testing.T) {
	// A router parameter trains at RouterLR (15x) and is
	// clamped to [-2.5, 2.5] after the update.
	p := gradParam([]int{1}, []float32{2.4}, []float32{-1})
	p.IsRouter = true
	opt := NewOptimizer([]*Tensor{p}, 0.01, 0)
	opt.Step()
	if p.Data[0] != 2.5 {
		t.Fatalf("router clamp: got %v, want exactly 2.5", p.Data[0])
	}
}

func TestAdamTimidMaskTripleLR(t *testing.T) {
	p := gradParam([]int{2}, []float32{0.2, -0.1}, []float32{0.5, 0.5})
	p.SetTimidMask([]bool{true, false})
	opt := NewOptimizer([]*Tensor{p}, 0.01, 0)
	opt.Step()
	// Element 0 is stagnant: 3x LR. Element 1: plain reference.
	want0 := adamReference([]float32{0.2}, []float32{0.5}, 0.03, 1)
	want1 := adamReference([]float32{-0.1}, []float32{0.5}, 0.01, 1)
	requireClose(t, "timid element (3x lr)", p.Data[:1], want0, 1e-5)
	requireClose(t, "non-timid element (1x lr)", p.Data[1:], want1, 1e-5)
}

func TestAdamClipGradientsAndZeroGrad(t *testing.T) {
	p := gradParam([]int{2}, []float32{0, 0}, []float32{3, 4})
	opt := NewOptimizer([]*Tensor{p}, 0.01, 1.0)
	opt.ClipGradients() // norm 5 > threshold 1: scale by 0.2
	requireClose(t, "clipped grads", p.Grad.Data, []float32{0.6, 0.8}, 1e-6)

	opt2 := NewOptimizer([]*Tensor{p}, 0.01, 0)
	opt2.ClipGradients() // threshold 0: no-op
	requireClose(t, "clip disabled", p.Grad.Data, []float32{0.6, 0.8}, 0)

	opt.ZeroGrad()
	requireClose(t, "zeroed grads", p.Grad.Data, []float32{0, 0}, 0)
}

func TestGetProfilePins(t *testing.T) {
	want := map[string]TrainingProfile{
		"aggressive": {Name: "Aggressive", LR: 2e-3, Lambda: 0.005, ClipThreshold: 2.0, HealThreshold: 0.70, WarmupSteps: 100},
		"stable":     {Name: "Stable", LR: 5e-4, Lambda: 0.01, ClipThreshold: 1.0, HealThreshold: 0.90, WarmupSteps: 500},
		"standard":   {Name: "Standard", LR: 1e-3, Lambda: 0.01, ClipThreshold: 1.0, HealThreshold: 0.85, WarmupSteps: 200},
		"anything":   {Name: "Standard", LR: 1e-3, Lambda: 0.01, ClipThreshold: 1.0, HealThreshold: 0.85, WarmupSteps: 200},
	}
	for name, w := range want {
		if got := GetProfile(name); got != w {
			t.Errorf("GetProfile(%q): got %+v, want %+v", name, got, w)
		}
	}
}

func TestCoolingOptimizer(t *testing.T) {
	p := gradParam([]int{2}, pat(2, 71), coef(2, 72))
	base := NewOptimizer([]*Tensor{p}, 0.01, 0)
	cool := &CoolingOptimizer{Base: base}

	cool.Trigger(2, 0.5)
	if !cool.IsActive || cool.Cooldown != 2 {
		t.Fatalf("after Trigger: active=%v cooldown=%d, want true/2", cool.IsActive, cool.Cooldown)
	}
	if got := base.GetLearningRate(); math.Abs(float64(got-0.005)) > 1e-7 {
		t.Fatalf("cooled LR: got %v, want 0.005", got)
	}

	// A schedule change during cooldown is recorded, not applied.
	cool.SetLearningRate(0.04)
	if got := base.GetLearningRate(); math.Abs(float64(got-0.005)) > 1e-7 {
		t.Fatalf("LR during cooldown: got %v, want still 0.005", got)
	}

	before := append([]float32{}, p.Data...)
	cool.Step() // cooldown 2 -> 1, still active
	if !cool.IsActive {
		t.Fatal("after 1 step: cooldown should still be active")
	}
	cool.Step() // cooldown expires: LR restored to the recorded 0.04
	if cool.IsActive {
		t.Fatal("after 2 steps: cooldown should be over")
	}
	if got := base.GetLearningRate(); math.Abs(float64(got-0.04)) > 1e-7 {
		t.Fatalf("restored LR: got %v, want 0.04", got)
	}
	moved := false
	for i := range p.Data {
		if p.Data[i] != before[i] {
			moved = true
		}
	}
	if !moved {
		t.Fatal("cooling steps did not update the parameter")
	}
}
