# bpe — words built from pieces

Byte-pair encoding, in one small file (`bpe.go`). The problem
it solves: word tokenization gives any word it never saw the
unknown marker, and the word is lost. BPE instead learns
**pieces**.

Training watches a pile of words and repeatedly merges the
letter pair that shows up together most — `e`+`a` becomes `ea`,
then `ea`+`r` becomes `ear`, and so on. After enough merges, a
word like "learning" spells itself out of pieces the model
knows: `learn` + `ing`. A word nobody ever listed still breaks
into pieces, so it reaches the model dented instead of deleted.

This is the small, general learner. (There is a second, much
larger BPE tokenizer in the tokenizer folder, trained on code
and conversation — same idea, different job. This one is the
one to read first, and the one the brains' training uses.)
Rung 03 of the examples trains it on eleven words and shows
the merges it learns.
