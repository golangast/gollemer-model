# gollemer-model

A neural network that trains and runs in pure Go, standard library
only — the engine under [gollemer-brains](https://github.com/golangast/gollemer-brains).
It knows nothing about meanings, commands, or scripts. It knows
numbers, and how to get better at guessing with them.

A neural network is a business that is bad at its job — until it
learns. Everything it does is three moves: **guess, blame, nudge.**
Forward is guessing. Backward is blaming. The update is a nudge.
This whole repository is those three moves, at bigger and bigger
sizes.

New here? [START_HERE.md](START_HERE.md) walks the whole system in six chapters, in reading order.

## The whole thing in five ideas

**1. A tensor is a box of numbers that remembers what made it.**
One number, a row of numbers, a grid of numbers — same box,
different shape. Every box also remembers which operation made
it, and from what. That memory is what makes learning possible.
*(package `tensor`)*

**2. Forward is guessing.**
Operations combine boxes into a prediction:
`prediction = input * weight + bias`. That one line, run over
whole boxes at once, is every guess this model ever makes.
*(the operations in `tensor`)*

**3. Loss is the reality check.**
The guess is compared to the right answer and the difference
becomes one number: how wrong we were. Big miss, big number.

**4. Backward is blaming.**
Because every box remembers what made it, blame can travel
backwards: the loss blames the guess, the guess blames the
weights that fed it, each in proportion to how much it caused.
Call `Backward` once and every weight in the building knows its
share. Nobody works out a gradient by hand — that is the entire
trick, and it is called autograd. *(method `Tensor.Backward`)*

**5. The update is a nudge.**
Each weight moves a little against its blame:
`weight = weight - learningRate * blame`. Repeat the four moves
— guess, check, blame, nudge — a few thousand times (the
repeats are called epochs) and the guesses get good.
*(package `nn`, the optimizer)*

Two shapes are built out of those five ideas:

- **A layer** is a box of weights with a forward pass. Stack
  layers and the blame passes through each one on its way down,
  like a memo through managers. Attention is one special layer:
  it learns how much each word should listen to each other word
  — a trust level, per word pair. *(package `nn`)*
- **The seq2seq model** is two stacks of layers with two jobs:
  the encoder reads a line of numbers and squeezes it into a
  summary; the decoder writes a new line of numbers, one at a
  time, glancing back at the input through attention.
  *(package `seq2seq`)*

Words become numbers before any of this starts: `vocab` is the
word list and each word's number, `tokenizer` cuts text into
pieces, `bpe` learns pieces for words nobody listed, and `data`
reads the example lines training learns from.

## Run the ideas

The examples are a ladder. Each rung is one idea, in a program
small enough to read whole, and each one runs:

```sh
go run ./examples/01_one_weight_learns   # one weight: guess, blame, nudge
go run ./examples/02_a_layer_learns      # a layer: the same, as a reusable part
go run ./examples/03_words_to_numbers    # words become numbers (vocab, tokenizer, bpe)
go run ./examples/04_encoder_decoder     # the whole model, taught three answers
go run ./examples/05_attention_looks     # attention: who listens to whom, printed
go run ./examples/06_backward_does_the_blaming  # blame down two roads, adding up
go run ./examples/07_watch_it_learn      # one answer, watched while it forms
```

## Read the code in this order

Four files carry the whole design. Everything else is those
files, wider:

1. `tensor/tensor.go` — the box: what a tensor is, and `Backward`.
2. `tensor/elementwise.go` — guessing: boxes combining, and how
   each operation hands blame back.
3. `nn/linear.go` — a layer: a box of weights with a forward.
4. `seq2seq/model.go` — the whole machine, encoder and decoder,
   in about 200 lines.

## The packages

These are layers 1 and 2 of the four-layer design gollemer-brains
is built in — words, then the model. Layers 3 and 4 (the brain,
meaning) live in gollemer-brains. Each package doc names its
layer and points back here.

- `tensor` — the Tensor type and its operations: the numbers
  everything else is built on.
- `nn` — the layers: linear, attention, LSTM, norms, embeddings,
  experts.
- `seq2seq` — the sequence-to-sequence model assembled from the
  layers: encoder, decoder, prediction, training.
- `vocab` — the model's word list: each word and its number.
- `tokenizer` — splitting text into the pieces the model reads.
- `bpe` — byte-pair encoding: learning and applying sub-word
  merges.
- `data` — reading training pairs from disk.

## Use

```sh
go get github.com/golangast/gollemer-model
```

Working on this repo and gollemer-brains at the same time: clone
both side by side and add a `go.work` file in the brains
checkout:

```
go 1.26.0

use .
use ../gollemer-model
```

so the brains build against your local engine instead of the
published version.

GPL-3.0.
