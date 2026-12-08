package nn

import (
	"math"
	"runtime"
	"sync"

	. "github.com/golangast/gollemer-model/tensor"
)

// An Optimizer updates a fixed set of parameters from their
// gradients, one Step at a time.
type Optimizer interface {
	Step()
	ZeroGrad()
	ClipGradients()
	SetLearningRate(lr float32)
	GetLearningRate() float32
	// ResetAllMoments wipes all Adam m/v accumulators so bad momentum can't
	// keep pushing weights in the wrong direction after a divergence event.
	ResetAllMoments()
}

// Adam is the Adam optimizer, with decoupled weight decay
// (AdamW), per-parameter gradient clipping by global norm, and
// a separate, higher learning rate for router parameters.
type Adam struct {
	parameters    []*Tensor
	learningRate  float32
	beta1         float32
	beta2         float32
	epsilon       float32
	t             int
	m             map[*Tensor]*Tensor // 1st moment vector
	v             map[*Tensor]*Tensor // 2nd moment vector
	ClipThreshold float32
	Lambda        float32 // Weight decay (Lambda)
	RouterLR      float32 // Different learning rate for router parameters
}

// NewOptimizer creates an Adam optimizer over parameters. The
// moment tensors are allocated lazily on the first Step: eager
// allocation would spike memory by 2× the parameter count,
// enough to trip the OOM killer on small machines.
func NewOptimizer(parameters []*Tensor, learningRate float32, clipThreshold float32) Optimizer {
	o := &Adam{
		parameters:    parameters,
		learningRate:  learningRate,
		beta1:         0.9,
		beta2:         0.999,
		epsilon:       1e-8,
		t:             0,
		m:             make(map[*Tensor]*Tensor),
		v:             make(map[*Tensor]*Tensor),
		ClipThreshold: clipThreshold,
		Lambda:        0.001,
		RouterLR:      learningRate * 15.0,
	}
	return o
}

// ClipGradients scales all gradients by one factor when their
// total L2 norm exceeds ClipThreshold, so the relative sizes of
// the gradients are preserved.
func (o *Adam) ClipGradients() {
	if o.ClipThreshold <= 0 {
		return
	}
	totalNorm := float32(0.0)
	for _, p := range o.parameters {
		if p.Grad != nil {
			for _, g := range p.Grad.Data {
				totalNorm += g * g
			}
		}
	}
	totalNorm = float32(math.Sqrt(float64(totalNorm)))
	if totalNorm > o.ClipThreshold {
		scale := o.ClipThreshold / totalNorm
		for _, p := range o.parameters {
			if p.Grad != nil {
				MulScalar(p.Grad.Data, scale, p.Grad.Data)
			}
		}
	}
}

// ResetAllMoments zeroes every moment accumulator and the
// step counter. Call it after a divergence rollback, so stale
// momentum cannot keep driving the weights the wrong way at
// the reduced learning rate.
func (o *Adam) ResetAllMoments() {
	for _, p := range o.parameters {
		if m, ok := o.m[p]; ok {
			for i := range m.Data {
				m.Data[i] = 0
			}
		}
		if v, ok := o.v[p]; ok {
			for i := range v.Data {
				v.Data[i] = 0
			}
		}
	}
	o.t = 0 // Restart the bias-correction schedule.
}

// SnapshotParameters copies every parameter's values into a
// map keyed by tensor pointer — a "best checkpoint" snapshot
// for RestoreParameters.
func (o *Adam) SnapshotParameters() map[*Tensor][]float32 {
	snap := make(map[*Tensor][]float32, len(o.parameters))
	for _, p := range o.parameters {
		clone := make([]float32, len(p.Data))
		copy(clone, p.Data)
		snap[p] = clone
	}
	return snap
}

// RestoreParameters writes a snapshotted weight copy back into the live
// parameter tensors and resets all Adam moments so training restarts cleanly.
func (o *Adam) RestoreParameters(snap map[*Tensor][]float32) {
	for _, p := range o.parameters {
		if saved, ok := snap[p]; ok && len(saved) == len(p.Data) {
			copy(p.Data, saved)
		}
	}
	o.ResetAllMoments()
}

// Step performs one optimization step. Parameters update in
// parallel across worker goroutines. A parameter whose timid
// mask marks a weight stagnant updates that weight at 3× the
// learning rate; router parameters are clamped to [-2.5, 2.5]
// after the update so the router cannot collapse onto one
// expert.
func (o *Adam) Step() {
	o.t++

	// Allocate the moment tensors up front, single-threaded:
	// the workers below read the maps concurrently.
	for _, p := range o.parameters {
		if p.Grad != nil {
			if _, ok := o.m[p]; !ok {
				o.m[p] = NewTensor(p.Shape, make([]float32, len(p.Data)), false)
				o.v[p] = NewTensor(p.Shape, make([]float32, len(p.Data)), false)
			}
		}
	}

	var wg sync.WaitGroup
	// Cap the workers: past 16, context switching costs more
	// than the parallelism gains.
	numWorkers := runtime.NumCPU()
	if numWorkers > 16 {
		numWorkers = 16
	}

	paramChan := make(chan *Tensor, len(o.parameters))
	for _, p := range o.parameters {
		if p.Grad != nil {
			paramChan <- p
		}
	}
	close(paramChan)

	for i := 0; i < numWorkers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for p := range paramChan {
				m := o.m[p].Data
				v := o.v[p].Data
				grad := p.Grad.Data
				param := p.Data

				lr := o.learningRate
				if p.IsRouter {
					lr = o.RouterLR
				}

				if p.TimidMask() != nil {
					b1t := float32(1.0 - math.Pow(float64(o.beta1), float64(o.t)))
					b2t := float32(1.0 - math.Pow(float64(o.beta2), float64(o.t)))

					mask := p.TimidMask()
					for i := range param {
						m[i] = o.beta1*m[i] + (1-o.beta1)*grad[i]
						v[i] = o.beta2*v[i] + (1-o.beta2)*grad[i]*grad[i]

						effectiveLR := lr
						if mask[i] {
							effectiveLR *= 3.0
						}

						mHat := m[i] / b1t
						vHat := v[i] / b2t
						denom := float32(math.Sqrt(float64(vHat))) + o.epsilon

						update := (mHat / denom) + (o.Lambda * param[i])
						param[i] -= effectiveLR * update
					}
				} else {
					AdamWUpdate(param, grad, m, v, lr, o.beta1, o.beta2, o.epsilon, o.Lambda, o.t)
				}

				if p.IsRouter {
					for i := range param {
						if param[i] > 2.5 {
							param[i] = 2.5
						}
						if param[i] < -2.5 {
							param[i] = -2.5
						}
					}
				}
			}
		}()
	}
	wg.Wait()
}

// ZeroGrad resets the gradients of all parameters in parallel.
func (o *Adam) ZeroGrad() {
	var wg sync.WaitGroup
	numWorkers := runtime.NumCPU()
	if numWorkers > 16 {
		numWorkers = 16
	}

	workCh := make(chan *Tensor, len(o.parameters))
	for _, p := range o.parameters {
		workCh <- p
	}
	close(workCh)

	for i := 0; i < numWorkers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for p := range workCh {
				p.ZeroGrad()
			}
		}()
	}
	wg.Wait()
}

func (o *Adam) SetLearningRate(lr float32) {
	o.learningRate = lr
	o.RouterLR = lr * 15.0 // Routers learn faster, for exploration.
}

// GetLearningRate returns the current learning rate.
func (o *Adam) GetLearningRate() float32 {
	return o.learningRate
}
