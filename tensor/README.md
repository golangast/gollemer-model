# tensor — the box of numbers

This folder is the bottom of the whole model. A **tensor** is a
box of numbers — one number, a row, a grid, a stack of grids —
that remembers which operation made it. That memory is what lets
blame travel backwards during training (idea 4 in the repo
README). Every other package in the engine is built out of the
boxes and operations in this folder.

## Start here (two files)

- `tensor.go` — what a Tensor is: the box itself, its shape, its
  gradient (the blame it has collected), and `Backward`, the
  call that sends blame down the whole chain.
- `elementwise.go` — the simplest operations: adding and
  multiplying boxes number-by-number, and how each one hands
  blame back to its inputs. Every other operation file follows
  this one's shape.

## The operations (one file each)

Each file holds one operation — the Tensor method, the operation
itself, and how it passes blame back. Read whichever one you
need; they do not depend on each other.

- `matmul.go` — multiplying two grids of numbers. The workhorse:
  layers are mostly this.
- `softmax.go` — turning a row of scores into probabilities that
  add up to 1. How the model picks a word.
- `activation.go` — the switches (tanh, sigmoid, ReLU): small
  curves that let layers bend instead of only stretch.
- `reduce.go` — collapsing a box: sums, averages, and picking
  the biggest entry.
- `reshape.go` — the same numbers in a different shape.
- `transpose.go` — flipping a grid on its side.
- `slice.go` — taking pieces out of a box, and putting them back.
- `split.go` — cutting a box into pieces, and gluing pieces
  together.
- `gather.go` — picking rows out of a box by number.
- `scalar.go` — a whole box times (or divided by) one number.
- `sampling.go` — choosing the next word by weighted dice roll
  instead of always taking the favourite.

## The small print

- `operation.go` — what an operation is: the remembered step.
  Each operation knows its inputs and how to hand each one its
  share of the blame. This is the machinery under idea 4.
- `iterators.go` — walking a big box in chunks, so the fast
  paths below can split the work.

## Speed plumbing — skip these

Nothing about *how the model works* lives in these files. They
are the same arithmetic, made faster on different machines, and
the plain versions above are what they speed up:

- `vec_math.go`, `vec_amd64.go`, `vec_arm64.go`, `vec_generic.go`
  — number-crunching loops, one per kind of processor.
- `simd_dispatch.go` — picking which loops to use at startup.
- `gpu_init_cpu.go`, `gpu_init_gpu.go`, `gpu_shader.go` — the
  optional graphics-card path.
- `blas_disabled.go` — a stand-in used when the fast math
  library is not compiled in.
