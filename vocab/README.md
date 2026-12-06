# vocab — the word list

The model never sees words; it sees numbers. This folder is the
list that translates: every word the model knows, and the
number it goes by. One file, `vocab.go` — the list itself, the
lookup both ways (word → number, number → word), and saving and
loading the list as part of a trained model.

Four numbers are reserved before any word is learned:

- `0` — `<pad>`: filler that makes lines in a batch the same
  length. It means nothing and is ignored.
- `1` — `UNK`: the unknown word. A word that is not on the list
  becomes this, and the word itself is lost — the problem the
  bpe folder exists to shrink.
- `2` — `<s>`: the start marker. A line fed to the model begins
  with it.
- `3` — `</s>`: the end marker. The model learns to emit this
  when the reply is finished.

Everything from 4 up is a real word, added in the order the
training data first used it. Rung 03 of the examples builds one
of these lists in front of you.
