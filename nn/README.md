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
- `attention.go` — words listening to each other inside the
  same line: every word looks at every other word and decides
  how much to trust each one. Several listeners ("heads") at
  once, each watching for a different kind of connection.
- `cross_attention.go` — the same listening, but across two
  lines: this is how the decoder looks back at the question
  while it writes the answer.
- `embedding.go` — turning word numbers into vectors (a word
  becomes a list of numbers the layers can work with), and
  marking each word's position in the line.
- `feed_forward.go` — the small two-step layer that sits after
  attention in every block: widen, switch, narrow.
- `experts.go` — a mixture of experts: several small layers
  side by side, with a router that picks the few best suited
  to each word instead of running all of them.
- `graph_network.go` — layers for data shaped like a web of
  connected things, where each thing learns from its
  neighbours. Not on the chat model's path; it is here because
  the kit is general.

## The two norms (read this before they trip you)

This folder holds **two different types with nearly the same
name**. It trips everyone:

- `layer_norm.go` — `LayerNorm`, the small one: it rescales
  each row of numbers to a standard size.
- `layer_normalization.go` — `LayerNormalization`, the fuller
  one, built for rows as wide as the model itself.

They are not interchangeable, and neither is a typo of the
other.

## The small print

- `optimizer.go` — the nudger: Adam, the update rule that moves
  every weight against its blame, with a memory of how each
  weight has been moving. Rung 04 of the examples trains with
  this.
- `layers.go` — 21 lines of shared bits that belong to no
  single layer: the save-format registration for two layer
  types, and a helper that adds blame safely.
- `doc.go` — the package doc only; no code.
