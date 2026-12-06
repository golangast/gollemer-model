# tokenizer — text into numbers, and back

A tokenizer cuts a line of text into pieces and looks each
piece up in the word list (the vocab folder). This folder holds
**three different tokenizers**, and knowing which is which is
most of understanding it:

- `tokenizer.go` — **the word tokenizer, the one the brains
  use.** It splits a line into whole words (it is careful around
  JSON punctuation) and turns each word into its vocab number.
  A word the list never saw becomes the unknown number.
- `bpe.go` — **a big subword tokenizer**, trained on Go source
  and conversation, with a vocabulary of about 16,000 pieces.
  Words are built from letter pieces, so unknown words survive
  as pieces instead of being lost. Note this is a *different,
  larger* machinery than the small learner in the bpe folder —
  same idea, different scale and job.
- `go_tokenizer.go` and `go_tokens.go` — **a lexer for Go source
  code**: it cuts Go programs into their real pieces (keywords,
  names, operators) the way the Go compiler sees them, for
  work that reads code rather than conversation.

Start with `tokenizer.go`. The other two exist for jobs the
brains don't do, and nothing on the chat path calls them.
