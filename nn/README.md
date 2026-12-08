# nn — the layers

A **layer** is a box of weights with a forward pass: numbers go
in one side, a guess comes out the other, and during training
the blame flows back through it to the weights inside. This
folder is the kit of layers the model is assembled from. Every
layer here works on tensors (the folder below this one) and
knows its own backward pass.

## Start here (two files)

- `linear.go` — the basic layer, and the shape of all the
  others: a grid of weights, a row of biases, `Forward` makes
  the guess, `Parameters` hands over everything that can learn.
  If you read rung 02 of the examples, this is that layer.
- `lstm_cell.go` — one memory cell: the small machine that
  reads a sequence one step at a time and decides what to
  remember, what to forget, and what to say. The model's
  encoder and decoder are built from these.

## The layers

- `lstm.go` — a stack of memory cells that reads a whole line
  in order, plus dropout (randomly muting cells during training
  so the rest don't get lazy).
- `attention.go` — words listening to each other: every word
  looks at every other word and decides how much to trust
  each one. Several listeners ("heads") at once, each
  watching for a different kind of connection. One shared
  implementation serves both layers in the file:
  self-attention (listening inside the same line) and
  cross-attention (the decoder looking back at the question
  while it writes the answer). The top of the file tells the
  whole story in plain words before any code.
- `embedding.go` — turning word numbers into vectors (a word
  becomes a list of numbers the layers can work with).
- `experts.go` — a mixture of experts: several small layers
  side by side, with a router that picks the few best suited
  to each word instead of running all of them.

## The small print

- `optimizer.go` — the nudger: Adam, the update rule that moves
  every weight against its blame, with a memory of how each
  weight has been moving. Rung 04 of the examples trains with
  this.
- `layers.go` — 21 lines of shared bits that belong to no
  single layer: the save-format registration for two layer
  types, and a helper that adds blame safely.
- `doc.go` — the package doc only; no code.
