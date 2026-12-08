# Start here

A guided walk through gollemer-model, in the order the system
itself works: **words → numbers → a guess → blame → a nudge →
an answer.** Six short chapters. Each one tells the idea in
plain words, names the files to read, and gives you one rung
of the examples ladder to run before moving on. Run the rung
first if you like — the chapters work in either order, as long
as you take them in this one.

Nothing here is new. The README tells the same story in five
ideas; this page just puts the code in walking order.

## 1. Words

The model never sees a letter. Before anything can be learned,
text has to be cut into pieces and each piece given a number.
The cutting is the tokenizer's job; the list of pieces and
their numbers is the vocabulary; pieces nobody listed are
built from smaller pieces the model *has* seen, which is what
bpe is for; and the example lines training learns from are
read in by data.

Read, in order:

1. `vocab/vocab.go` — the word list: each word, its number.
2. `tokenizer/tokenizer.go` — cutting a line into pieces.
3. `bpe/bpe.go` — learning pieces for unlisted words.
4. `data/data.go` — reading training pairs from disk.

Run: `go run ./examples/03_words_to_numbers`

## 2. Numbers

A word's number is just its name tag. The real work is done by
boxes of numbers — tensors. One number, a row, a grid: same
box, different shape. Every box also remembers which operation
made it and from what, and that memory is what makes learning
possible later. This chapter is the foundation; the two files
here are the two halves of the trick — the box, and the
records of what was done to it.

Read, in order:

1. `tensor/tensor.go` — the box: what a tensor is, and the
   memory it carries. (Its `Backward` belongs to chapter 4;
   skim it now, come back then.)
2. `tensor/operation.go` — the records: one per operation,
   each holding its inputs and its one rule for handing
   blame back.

Run: `go run ./examples/01_one_weight_learns` — one weight,
one bias, and the box doing the whole job at the smallest
size there is.

## 3. A guess

Forward is guessing. Operations combine boxes into a
prediction — `prediction = input * weight + bias`, run over
whole boxes at once. Layers are the reusable form of that
line: a box of weights with a forward pass. Attention is the
special layer, the one that lets each word decide how much to
listen to each other word. And the seq2seq model is two
stacks of layers: the encoder reads a line of numbers and
squeezes it into a summary, the decoder writes a new line,
one word at a time, glancing back at the input.

Read, in order:

1. `tensor/elementwise.go` — boxes combining: guessing, one
   operation at a time.
2. `nn/linear.go` — a layer: a box of weights with a forward.
3. `nn/attention.go` — listening: the idea block at the top
   tells the whole story before the code starts.
4. `seq2seq/model.go` — the whole machine on one page.
5. `seq2seq/encoder.go`, then `seq2seq/decoder.go` — reading
   a line in; writing a line out.

Run: `go run ./examples/02_a_layer_learns`, then
`go run ./examples/05_attention_looks`.

## 4. Blame

A guess is compared to the right answer and the difference
becomes one number — the loss, how wrong we were. Then blame
travels backwards. Because every box remembers what made it,
the loss can blame the guess, the guess can blame the weights
that fed it, each in proportion to how much it caused. Call
`Backward` once and every weight in the building knows its
share. A weight reached by two roads is blamed down both, and
the shares add.

Read, in order:

1. `tensor/tensor.go` again — `Backward` itself, now with a
   guess's whole family in mind.
2. `seq2seq/train.go` — blame at model size. The training
   loop calls each layer's own Backward by hand, in reverse
   order; the top of the file says why there is no single
   graph for `Tensor.Backward` to walk here.

Run: `go run ./examples/06_backward_does_the_blaming` — one
weight, two roads, the shares adding up in plain sight.

## 5. A nudge

Each weight moves a little against its blame:
`weight = weight - learningRate * blame`. That is the whole
of learning. An optimizer is that nudge with a memory — it
keeps track of how each weight has been behaving and sizes
each step accordingly. Repeat guess, blame, nudge a few
thousand times (the repeats are epochs) and the guesses get
good. Training is nothing but this chapter, looped.

Read, in order:

1. `nn/optimizer.go` — the nudge, with its memory.
2. `seq2seq/train.go` again — the loop that repeats the
   three moves over a batch of examples.

Run: `go run ./examples/07_watch_it_learn` — one question,
asked out loud while the model learns it, so you can watch
the answer form instead of just watching a number fall.

## 6. An answer

A trained model answers the way it was taught to write: one
word at a time, each step picking from its whole vocabulary.
Greedy answering takes the single best word each step; beam
answering keeps a few candidate lines alive and lets the best
total win. And when the right word is a name or an exact
phrase from the question itself, the model can point at the
input and copy the word instead of generating it — the
copying mechanisms exist because a fixed vocabulary can
never contain every name it will meet.

Read, in order:

1. `seq2seq/predict.go` — answering: greedy and beam, in
   plain words at the top.
2. `seq2seq/copying_from_input.go` — pointing instead of
   generating: the shared idea, with the other two copying
   files as its variations.

Run: `go run ./examples/04_encoder_decoder` — the whole
model, taught three answers, answering. You have now walked
every piece of it.
