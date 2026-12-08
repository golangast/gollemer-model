// Part 3 — the company gets ears: words become numbers.
//
// Part 3 of the series walks into the Neural Corporation's
// front office. The Receptionist (embeddings) turns each
// word into a profile of numbers. The Spotlight (attention)
// decides which word in a sentence matters right now, using
// the Dot Product — the "secret handshake" between two
// profiles. Then the paperwork explodes: sentences become
// matrices, matrices stack into tensors, and the loops nest
// four deep. At the end, the company stops calculating and
// starts creating: a Softmax turns raw scores into
// percentages and the machine guesses the next word.
//
// The article tells the story in snippets, so this program
// runs its four scenes in the article's own order, with the
// article's own numbers.
//
// Run it:
//
//	go run ./build-your-own/part3
package main

import (
	"fmt"
	"math"
)

// Our "Receptionist" looks up the trait profile for each word.
var EmbeddingTable = map[string][]float64{
	"excellent": {0.9, 0.5, 0.9},   // Professional, Happy, High-energy
	"broken":    {-0.2, 0.8, -0.9}, // Unprofessional, Urgent, Sad
}

func GetWordProfile(word string) []float64 {
	profile, exists := EmbeddingTable[word]
	if !exists {
		return []float64{0, 0, 0}
	}
	return profile
}

// Word represents a Token with its trait vector.
type Word struct {
	Text   string
	Vector []float64
}

// DotProduct calculates the "Similarity Score" between two words.
// In our analogy: how much does the Director think these two
// workers should talk?
func DotProduct(v1, v2 []float64) float64 {
	sum := 0.0
	for i := range v1 {
		sum += v1[i] * v2[i]
	}
	return sum
}

func main() {
	// --- Step 1: Making Words Digital ---
	// To a computer, "Excellent" is just a string. To the
	// company, it is a profile of vibes. A word the
	// Receptionist has never seen gets a blank profile.
	fmt.Println("--- The Receptionist hands out profiles ---")
	for _, word := range []string{"excellent", "broken", "surprise"} {
		fmt.Printf("%s: %v\n", word, GetWordProfile(word))
	}

	// --- Step 2: The Spotlight (Attention) ---
	// Does "Bank" relate more to "Money" or "River"?
	// Trait Vectors: [Finance-Vibe, Nature-Vibe]
	bank := Word{"Bank", []float64{1.0, 1.0}}   // Could be either!
	money := Word{"Money", []float64{2.0, 0.1}} // Very Financial
	river := Word{"River", []float64{0.1, 2.0}} // Very Nature-based

	sentence := []Word{bank, money, river}

	fmt.Println("\n--- The Spotlight falls on... ---")
	for _, contextWord := range sentence {
		// Calculate Raw Score (Similarity)
		score := DotProduct(bank.Vector, contextWord.Vector)

		// Softmax-like normalization (simplified).
		// This turns the raw score into a "Spotlight Intensity"
		intensity := math.Exp(score)

		fmt.Printf("Attention to '%s': %.2f intensity\n", contextWord.Text, intensity)
	}

	// --- Step 3: Scaling Up (Matrices & Tensors) ---
	// First, the raw way: two words meet a table of weights,
	// no helpers, no abstraction — just indexing bureaucracy.
	//
	// 1. DATA: 2 words (Rows), 3 traits per word (Cols)
	// Word A: [1.0, 2.0, 3.0], Word B: [4.0, 5.0, 6.0]
	aRows, aCols := 2, 3
	matrixA := []float64{
		1.0, 2.0, 3.0,
		4.0, 5.0, 6.0,
	}

	// 2. WEIGHTS: 3 traits (Rows), 2 output categories (Cols)
	// These weights transform 3 traits into 2 sentiments (e.g., Happy vs. Sad)
	bCols := 2
	matrixB := []float64{
		0.1, 0.2,
		0.3, 0.4,
		0.5, 0.6,
	}

	// 3. RESULT: Must be [aRows x bCols] -> [2 x 2]
	result := make([]float64, aRows*bCols)

	// THE RAW TRIPLE LOOP
	for i := 0; i < aRows; i++ { // For each Word
		for j := 0; j < bCols; j++ { // For each Category (Expert)
			var sum float64
			for k := 0; k < aCols; k++ { // For each Trait in the word
				valA := matrixA[i*aCols+k]
				valB := matrixB[k*bCols+j]
				sum += valA * valB
			}
			result[i*bCols+j] = sum
		}
	}
	fmt.Printf("\nTwo words, scored the raw way: %v\n", result)

	// Then the tensor way: a whole batch at once.
	// A 3D Tensor: [2 Sentences] x [2 Words] x [3 Traits].
	// Think of it as a 2-story building, 2 rooms per floor,
	// 3 people per room.
	tensor := [][][]float64{
		{ // Sentence 1
			{1.0, 0.2, 0.3}, // Word 1 traits
			{0.1, 1.1, 0.5}, // Word 2 traits
		},
		{ // Sentence 2
			{0.5, 0.5, 0.1}, // Word 1 traits
			{0.0, 0.2, 0.9}, // Word 2 traits
		},
	}

	// The "Weights" Matrix (3 Traits -> 1 Sentiment Score)
	weights := []float64{0.8, 0.1, 0.1}

	fmt.Println("--- Global HQ Tensor Processing ---")

	// The Quadruple Loop (Processing the entire Batch)
	for s := 0; s < len(tensor); s++ { // Loop through Sentences
		fmt.Printf("Processing Sentence %d:\n", s+1)
		for w := 0; w < len(tensor[s]); w++ { // Loop through Words
			var score float64
			for t := 0; t < len(tensor[s][w]); t++ { // Loop through Traits
				score += tensor[s][w][t] * weights[t]
			}
			fmt.Printf("  Word %d Sentiment Score: %.2f\n", w+1, score)
		}
	}

	// --- Step 4: The Generative Leap ---
	// The model sees "The cat sat on the..." and turns its
	// raw scores into a clean list of percentages.
	//
	// Our "Vocabulary" (The words the CEO knows)
	vocab := []string{"mat", "floor", "refrigerator"}

	// Raw scores calculated by our Tensor/Matrix bureaucracy.
	// "mat" got the highest score from the attention layer.
	logits := []float64{5.0, 2.0, -1.0}

	probabilities := Softmax(logits)

	fmt.Println("\n--- Next Word Probabilities ---")
	for i, word := range vocab {
		fmt.Printf("%s: %.2f%%\n", word, probabilities[i]*100)
	}

	// The "Generation" step: Choose the highest probability
	fmt.Printf("\nAI Output: 'The cat sat on the %s.'\n", vocab[0])
}

// Softmax turns raw scores into probabilities that sum to 100%.
func Softmax(scores []float64) []float64 {
	var sum float64
	probs := make([]float64, len(scores))

	for _, s := range scores {
		sum += math.Exp(s)
	}

	for i, s := range scores {
		probs[i] = math.Exp(s) / sum
	}

	return probs
}
