# seq2seq — the whole model

Sequence to sequence: a line of numbers goes in, a different
line of numbers comes out. One stack of layers — the **encoder**
— reads the input line and squeezes it into a summary. A second
stack — the **decoder** — writes the reply one word at a time,
starting from that summary and glancing back at the input as it
goes. This is the machine the brains train; rung 04 of the
examples trains a tiny one in front of you.

There are two generations of the machine in this folder, and
telling them apart is most of understanding it:

- **The base model** (`model.go`, `encoder.go`, `decoder.go`,
  `predict.go`, `train.go`) — the simple one: LSTM encoder and
  decoder, nothing else. Small, readable, and what rung 04 uses.
- **The layers model** (`layers.go` and the `predict_layers` /
  `train_layers` files) — the full transformer the brains
  actually run: attention, a reply built as a frame with slots,
  and the copying machinery below. Same job, more machinery.

## Start here (two files)

- `model.go` — the base model in one file: the type, how it is
  built, its forward pass, and how it is saved to and loaded
  from a file.
- `predict.go` — the base model answering: encode the question,
  then write the reply word by word until the end marker.

## The layers model

- `layers.go` — the LayersModel itself: the full transformer,
  its switches, and its save/load.
- `layers_config.go` — just the switches: which optional pieces
  are on (attention, slots, copying, and friends).
- `predict_layers.go` — the layers model answering, the entry
  point the brains call.
- `predict_frame.go` — a reply starts as a frame — a shape with
  slots — and this file fills the slots and repairs a frame
  whose pieces disagree.
- `predict_render.go` — turning a settled frame into the final
  words.
- `predict_layers_sample.go` — the same answer path, but
  rolling weighted dice at each word instead of always taking
  the favourite. Warmer, less predictable replies.
- `frame_words.go` — which words count as content and which are
  glue (the, a, is…): a frame's topic is built from content
  words only.

## Training

- `train.go` — training the base model, one batch at a time.
- `train_layers.go` — training the layers model.
- `train_combine.go` — a bookkeeping step inside layers
  training: merging two kinds of word vectors for a batch, and
  scattering the blame back afterwards.
- `train_heads.go` — the small output heads of the layers model
  (the pieces that pick the frame's parts) and their training
  math.

## Copying — saying a word by pointing at it

Some words should not be generated; they should be carried
across word-for-word — a name from the question, an identifier
from earlier in the answer. Three mechanisms, three jobs:

- `copying_from_input.go` — the pointer-generator (the code
  calls it ptrgen): at each step the decoder may point at a
  word in the *input* and copy it into the reply.
- `copying_from_input_verbatim.go` and
  `copying_from_input_verbatim_indexed.go` — the stricter
  variants used for code-like domains, where copied spans must
  match exactly, character for character.
- `train_copying_from_input.go` — training the pointer to point
  at the right word.
- `copy.go` — a different direction: pointing back at a word
  the decoder *already said*, so long answers keep their own
  names straight.

## The small print

- `beam.go` — beam search: instead of committing to one reply
  as it goes, keep the best few half-written replies and let
  them compete. Used by the base model's traced predictions.
- `doc.go` — the package doc only; no code.
