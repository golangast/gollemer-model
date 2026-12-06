// Words to numbers.
//
// The model only ever sees numbers. So before any guessing can
// happen, words have to become numbers — and that small job has
// three parts, each its own package:
//
//   - vocab:     the word list. Every word the model knows, and
//     the number that stands for it.
//   - tokenizer: cuts a line of text into words and looks each
//     one up in the list.
//   - bpe:       for words the list never saw — instead of
//     giving up, it builds them from pieces of words it did see.
//
// Run it:
//
//	go run ./examples/03_words_to_numbers
package main

import (
	"fmt"
	"strings"

	"github.com/golangast/gollemer-model/bpe"
	"github.com/golangast/gollemer-model/tokenizer"
	"github.com/golangast/gollemer-model/vocab"
)

func main() {
	// The word list starts with four numbers already taken:
	// padding, the unknown-word marker, and the start and end
	// markers a line gets when it is fed to the model.
	v := vocab.NewVocabulary()

	sentences := []string{"the cat sat", "the dog sat", "the cat ran"}
	for _, s := range sentences {
		for _, word := range strings.Fields(s) {
			v.AddToken(word)
		}
	}

	fmt.Println("the word list:")
	for id := 0; id < v.Size(); id++ {
		fmt.Printf("  %2d  %s\n", id, v.GetWord(id))
	}

	// The tokenizer turns a line into the numbers, and back.
	tok, err := tokenizer.NewTokenizer(v)
	if err != nil {
		panic(err)
	}
	ids, err := tok.Encode("the cat sat")
	if err != nil {
		panic(err)
	}
	back, err := tok.Decode(ids)
	if err != nil {
		panic(err)
	}
	fmt.Printf("\n\"the cat sat\"  ->  %v  ->  %q\n", ids, back)

	// A word the list never saw becomes the unknown marker —
	// the word itself is lost. Watch "bird":
	ids, err = tok.Encode("the bird sat")
	if err != nil {
		panic(err)
	}
	fmt.Printf("\"the bird sat\" ->  %v   (bird is %d: unknown)\n", ids, v.UnkID)

	// bpe is the answer to that loss. It studies a pile of words
	// and learns which letter pairs show up together most —
	// merge those, repeat. After training, any word, seen or
	// not, can be spelled out of the learned pieces.
	words := []string{
		"learn", "learn", "learn", "learns", "learning", "learned",
		"teach", "teach", "teaches", "teaching", "teacher",
	}
	pieces := bpe.Train(words, 12)
	fmt.Println("\nthe first merges bpe learned (most common pairs first):")
	for i, m := range pieces.Merges() {
		if i >= 5 {
			break
		}
		fmt.Printf("  %q + %q -> %q\n", m.A, m.B, m.A+m.B)
	}
	for _, word := range []string{"learning", "teacher", "learned"} {
		fmt.Printf("%-10q in pieces: %v\n", word, pieces.EncodeWord(word))
	}
}
