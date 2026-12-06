# data — reading the lessons

One file (`data.go`), one job: reading training pairs from
disk. A **pair** is a line the model is shown and the answer it
should learn to give — the lessons every training run in this
engine learns from.

The format is the whole contract, and it is deliberately
simple: one JSON object per line (a .jsonl file), with an
`input` and an `output`:

```json
{"input": "hello", "output": "Hi! How are you?"}
```

Pairs can carry extra labels saying what a line *means* (its
intent); those rows teach the classifier in gollemer-brains
rather than this model, and this loader is what reads them in
for both. If you understand the two fields above, you
understand this folder.
