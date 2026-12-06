# gollemer-model

The engine under [gollemer-brains](https://github.com/golangast/gollemer-brains):
a small neural network that trains and runs in pure Go, standard library
only. It knows nothing about meanings, commands, or scripts — that layer
lives in gollemer-brains, which imports this module.

## The packages

These are layers 1 and 2 of the four-layer design gollemer-brains
is built in — words, then the model. Layers 3 and 4 (the brain,
meaning) live in gollemer-brains. Each package doc names its layer
and points back here.

- `tensor` — the Tensor type and its operations: the numbers everything
  else is built on.
- `nn` — the layers: linear, attention, LSTM, norms, embeddings, experts.
- `seq2seq` — the sequence-to-sequence model assembled from the layers:
  encoder, decoder, prediction, training.
- `vocab` — the model's word list: each word and its number.
- `tokenizer` — splitting text into the pieces the model reads.
- `bpe` — byte-pair encoding: learning and applying sub-word merges.
- `data` — reading training pairs from disk.

## Use

```sh
go get github.com/golangast/gollemer-model
```

Working on this repo and gollemer-brains at the same time: clone both
side by side and add a `go.work` file in the brains checkout:

```
go 1.26.0

use .
use ../gollemer-model
```

so the brains build against your local engine instead of the published
version.

GPL-3.0.
