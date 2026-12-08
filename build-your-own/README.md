# Build Your Own — a neural network is just a business

This track mirrors Zachary Endrulat's Medium series **Basic Neural
Network** into this repository, so you can read the story and run its
programs side by side:

- [Part 1 — Basic Neural Network](https://medium.com/@snippet22/basic-neural-network-620f966a0579)
- [Part 2 — The Corporate Deep-Dive](https://medium.com/@snippet22/neural-network-part-2-the-corporate-deep-dive-2099c87096da)
- [Part 3 — The Voice of the Machine (NLP)](https://medium.com/@snippet22/part-3-the-voice-of-the-machine-nlp-3c43acafdf07)
- [Part 4 — The Generative Leap](https://medium.com/@snippet22/part-4-the-generative-leap-41d557510488)

The series' one idea: **a neural network is just a business that's bad
at its job — until it learns.** You don't need a math degree. You need
to watch how a CEO, a Manager, and a Worker handle a mistake.

So that's how this page works. Every concept shows up as a person with
a job first. The code arrives in snippets of a few lines, and no
snippet uses anything you haven't already met. Each part ends with
one complete program you can run — that's the first time you meet a
whole file, and by then every line in it is an old friend.

---

## Part 1 — The startup: one weight, then two scouts

Every business in this series runs on three moves:

- **Forward Pass (The Vision):** The CEO makes a plan. It doesn't
  matter if it's wrong yet; you just need a starting point.
- **Loss (The Reality):** The market tells the CEO how wrong the plan
  was.
- **Backward Pass (The Accountability):** The blame travels the
  **Chain of Command**. The CEO doesn't go to the factory floor; the
  CEO tells the Manager, and the Manager tells the Worker.

### The guess

You have to start somewhere, and that somewhere is a weight, a bias,
and an input. The whole forward pass is one line:

```
prediction = input * weight + bias
```

The weight is how much the CEO trusts the input. The bias is the
CEO's own lean, added no matter what the input says.

### The reality check

How do we see if the prediction is right or wrong? We subtract the
right answer:

```go
upstreamGradient := prediction - target // target is the right answer
```

That's the loss, in its simplest clothes: the gap itself. Positive
means we guessed too high, negative means too low, and the size says
by how much. Everything in the backward pass is built out of this one
number — it's what went wrong, before anyone decides whose fault it
is.

### The gatekeeper

One more employee before we can blame anyone: the switch that lets
positive values through and stops negative ones cold. Think of a
customer who is just wasting the company's time — they're done with
them.

```go
func ReLU(z float64) float64 {
    if z > 0 {
        return z
    }
    return 0
}
```

Keep this gate in mind. Later, it decides who is allowed to receive
blame.

### The blame

The prediction was way off. Who gets blamed, and by how much? The
weight's share is the error times the input:

```go
wGrad = upstreamGradient * input
```

Why the input? Because the input is the weight's **responsibility**.
The bigger the input was, the more the weight's opinion moved the
guess — you're dealing in percentages, in how much each number
contributed. The bias, which adds itself at full strength every
time, takes the error itself as its share:

```go
bGrad := upstreamGradient * 1.0 // the bias's blame is always just the error
```

And then the nudge — the line where the actual learning happens:

```go
weight = weight - (learningRate * wGrad)
```

Step against the blame, by a small amount. The learning rate is how
big that step is: too big and you leap clean over the answer, too
small and you never arrive.

### Practice rounds

Set the stage with the article's numbers — a weight of 0.5, a bias of
1.0, an input of 10, and a target of 5 — and then just repeat the
four moves, a hundred times:

```go
for epoch := 0; epoch < 100; epoch++ {
    prediction := (input * weight) + bias  // 1. guess
    upstreamGradient := prediction - target // 2. how far off?
    wGrad := upstreamGradient * input       // 3. the weight's blame
    bGrad := upstreamGradient * 1.0         //    the bias's blame
    weight -= learningRate * wGrad          // 4. nudge
    bias -= learningRate * bGrad
}
```

Each round is called an **epoch** — one practice lap. Guess, reality,
blame, nudge. That's the whole of Part 1's first half, and honestly
the whole of everything that follows: the rest of the series just
adds more employees.

- **Forward Pass** is the guessing phase. 🎲
- **Loss** (`prediction - target`) finds the error. 📏
- **Backward Pass** calculates the blame. 👈
- **Update** nudges the weights toward a better guess. 🛠️

### Layer 2: the bouncer hires scouts

Why would a business need a second layer? Because one check can only
check one thing. Picture a bouncer at a door: he needs to check age
**and** style. One line of math can ask one question; two questions
need help. That help is a hidden layer — and it's where the network
stops being a calculator and starts being a learning machine.

So the bouncer hires two **scouts**, and his own job changes: he no
longer looks at the customer directly. He listens to his scouts and
decides how much to **trust** each one.

- **Scout A** starts with a small positive weight: `w1_a = 0.2`.
- **Scout B** starts negative, `w1_b = -0.5` — he's looking for the
  bad things.
- **The Final Bouncer** holds the trust: `w2_a = 0.4` in Scout A,
  `w2_b = 0.8` in Scout B. Learning rate 0.01 this time — a bigger
  company moves more carefully. Input still 10, target still 5.

The forward pass is the same old line, twice, with a gate in the
middle:

```go
hidden_pred = input * w + b1     // a scout forms an opinion
hidden_output = ReLU(hidden_pred) // the gate: only positive reports travel up
```

…and then the bouncer combines what survived:

```go
final_prediction := (hidden_output * w2) + b2
```

Really, all we did was add another set of weights and biases. But now
the blame has a journey to make, and it goes in five steps:

**1. The CEO identifies the mistake.** The disappointment is the same
gap as always:

```go
upstreamGradient := final_prediction - target
```

**2. The Manager takes their share.** The bouncer's blame for
trusting Scout A is the error times what Scout A actually said:

```go
w2Grad := upstreamGradient * hidden_out_a // trust in Scout A
b2Grad := upstreamGradient * 1.0          // general oversight
```

**3. The memo passes through the gate.** Before a scout can be
blamed, the manager checks whether his gate was even open. A scout
whose opinion was negative was silenced by ReLU on the way up — he
was already tuned out, and no blame travels back through a closed
gate:

```go
error_a := (upstreamGradient * w2_a) * ReLUDerivative(hidden_pred_a)
```

Notice the shape of that line: the error, times how much the bouncer
trusted the scout, times whether the gate was open. That *is* the
chain rule, wearing a memo's clothes.

**4. The Worker takes their share.** The scout's own weight is
blamed the way every weight is blamed — the error that reached him,
times his input:

```go
w1a_grad := error_a * input
b1a_grad := error_a * 1.0
```

**5. Everyone nudges.** Bouncer and scouts alike step against their
blame:

```go
w2 -= learningRate * w2Grad
w1 -= learningRate * w1Grad
```

If you feel like you're losing the mental model, just remember:
**forward is for guessing, backward is for blaming.** The more layers
you have, the more people there are to share the blame — which is
exactly how the network learns which specific employee needs to do
better next time.

▶ **Run the whole of Part 1:** `go run ./build-your-own/part1` —
watch the bouncer's error shrink, round after round, as the blame
finds the right employees.

---

## Part 2 — The Fortune 500

The startup grew up. Part 2 levels the company up to a Fortune 500
corporation, adds a floor to the chain of command, and teaches the
company two executive tricks. The vocabulary grows by two words:

- **Dropout:** "Random Sick Days." Forcing the team to work harder by
  sending some of them home.
- **Softmax:** "The Final Vote." Turning messy guesses into clean
  0–100% scores.

### A longer chain of command

1. **The Worker (Layer 1):** In the trenches, looking at raw data —
   "leather shoes."
2. **The Manager (Layer 2):** Groups details into a vibe — "this
   looks professional."
3. **The Director (Layer 3):** Big-picture strategy — "is this a
   VIP?"
4. **The CEO (Output):** The final decision — "let them in" or "kick
   them out."

Data moves **up** the ladder, each level filtering through its ReLU:

```go
layer1_out := ReLU((input * w1) + b1)      // Workers report
layer2_out := ReLU((layer1_out * w2) + b2) // Managers summarize
prediction := (layer2_out * w3) + b3       // Directors strategize
loss := prediction - target                // Market reality check
```

### The Rule of Blame

The CEO found out the company is losing money, and a Backpropagation
Memo goes down the chain. The rule for writing it:

> *By multiplying `loss * w3`, we are asking: "How much of this total
> error came from this specific Manager?"*

The Director's own trust-weight takes the first share, exactly as
the bouncer's did:

```go
w3_grad := loss * layer2_out
b3_grad := loss * 1.0
```

Then comes the line Part 2 calls the **Magic Line** — the memo
passing from the Director to the Manager, through the Director's
trust and the Manager's gate:

```go
layer2_error := (loss * w3) * ReLUDerivative(layer2_pred)
w2_grad := layer2_error * layer1_out
```

And the same move again, one floor down, because there is nothing
new to learn here — it's scouts and bouncers all the way down:

```go
layer1_error := (layer2_error * w2) * ReLUDerivative(layer1_pred)
w1_grad := layer1_error * input
```

Once blamed, every employee adjusts their weights slightly, so they
don't get yelled at tomorrow. Same nudge as Part 1, six times over.

### Dropout: the day-off strategy

Companies get lazy if they rely on one star employee. So each round,
some workers are randomly sent home:

```go
func Dropout(input float64, rate float64) (float64, bool) {
    if rand.Float64() < rate {
        return 0, false // Employee stayed home (deactivated)
    }
    return input / (1 - rate), true
}
```

(`rate` is between 0 and 1 — 0.5 means a 50% chance of staying home.
The workers who show up speak a little louder — the division — so
the total energy of the network stays the same.)

The beautiful consequence is in the backward pass: **a worker who
stayed home takes zero blame.** You can't fire someone for a mistake
made on their day off. So the blame is only dealt when the worker
actually showed up:

```go
w2_grad := 0.0
if active {
    w2_grad = loss * l1_out_dropped
}
```

Round after round, different people are missing, and the weights end
up learning a truth that works regardless of who is in the office.

### The Final Vote: multiple outputs and Softmax

A huge company's CEO doesn't answer yes-or-no. He chooses between
categories: **VIP, General, or Banned.** Three raw scores arguing
with each other aren't a decision, so Softmax acts as the Voice of
Reason — it turns the screaming match into calm percentages that add
up to 100%:

```go
probabilities[i] = math.Exp(s - max) // subtract the biggest score first,
                                    // so the numbers can't explode
```

…and then each score's share of the total becomes its percentage.
The full function is in Part 2's program; the idea is just that —
exponentiate, then divide by the total.

The article sets the vote up with these numbers: the input lowered
to 1.0 for stability, the truth being "General," and the learning
rate dialed back to 0.01:

```go
targets := []float64{0.0, 1.0, 0.0}  // General is the correct answer
w1 := []float64{0.1, 0.2, 0.3, 0.4}  // 4 Workers
```

Four workers report up, a 3×4 table of trust turns their reports
into three raw scores (its rows start at 0.1 for VIP, 0.2 for
General, 0.3 for Banned), Softmax holds the vote — and the blame for
each category is the same gap as ever, just in percentage clothes:

```go
loss := predictions[i] - targets[i] // Prediction % − Target %
```

### The Bureaucracy

Notice what happened to the code along the way: it filled up with
`for` loops.

```go
for i := 0; i < 4; i++ {
    worker_outs[i] = ReLU(input * w1[i])
}
```

That's not a failure — it's what growth looks like. Managing the
metrics of a 500-person company by hand is nearly impossible, which
is exactly why data scientists reach for libraries: they're the HR
departments of coding.

If your head is spinning, hold onto the Corporate Rule:

> **Data goes up, Blame goes down.**

▶ **Run Part 2's vote:** `go run ./build-your-own/part2` — watch the
percentages move as the company learns that this customer is
General.

---

## Part 3 — The company gets ears

So far the company has only ever been handed numbers. Part 3 gives
it ears: words walk in the front door. The NLP vocabulary:

- **Tokens:** Breaking a sentence into individual envelopes (words or
  characters).
- **Embeddings (The Receptionist):** Turning a word into a list of
  numbers so the math can begin.
- **Vector Space (The Filing Cabinet):** A map where words with
  similar meanings are filed in the same drawer.
- **Attention (The Spotlight):** Deciding which word in a sentence is
  the most important right now.
- **Context (Reading the Room):** Figuring out if "Apple" is a fruit
  or a tech company.
- **Transformers (Parallel Bureaucracy):** Hiring 1,000 workers to
  read a whole book at once instead of one page at a time.

### Step 1: making words digital

To a computer, "Excellent" is just a string. To this company, it's a
profile of emotions and professional vibes, handed out by the
Receptionist:

```go
"excellent": {0.9, 0.5, 0.9},   // Professional, Happy, High-energy
"broken":    {-0.2, 0.8, -0.9}, // Unprofessional, Urgent, Sad
```

Each word gets a row of numbers — its **embedding** — and words with
similar meanings get similar rows, so they land in the same drawer
of the Filing Cabinet. A word the Receptionist has never seen gets a
blank profile: all zeros.

### Step 2: the Spotlight

How does the company decide which word matters right now? With a
**dot product** — the secret handshake between two profiles. Line
the two rows up, multiply matching traits, and add:

```go
func DotProduct(v1, v2 []float64) float64 {
    sum := 0.0
    for i := range v1 {
        sum += v1[i] * v2[i]
    }
    return sum
}
```

Big total, close relatives. Take "Bank": its profile is
`{1.0, 1.0}` — half Finance-vibe, half Nature-vibe, perfectly
balanced, could be either. Put it next to "Money" `{2.0, 0.1}` and
"River" `{0.1, 2.0}` and the handshakes come out equal — which is
the whole point. The word alone doesn't decide. The company it keeps
does. That's context, and attention is the spotlight that measures
it.

### Step 3: the paperwork explodes

One word at a time is slow, so the real world multiplies whole
tables at once — matrix multiplication. Stack matrices on top of
each other, like a skyscraper of spreadsheets, and you have a
**tensor**: Part 3's program processes `[2 sentences] × [2 words] ×
[3 traits]` in one pass. Count the loops, though: three for the
matrix, four for the batch. Add attention heads or more layers and
you're at six or seven nested loops — the end of the road for manual
coding, and the reason the real engine (the one this repository
holds) exists.

### Step 4: the Generative Leap

Finally, the company stops calculating and starts creating. Give it
*"The cat sat on the…"* and a Softmax turns its raw scores — the
**logits** — into a clean list of percentages:

```go
logits := []float64{5.0, 2.0, -1.0} // mat, floor, refrigerator
```

Run the numbers and "mat" takes 95% of the vote, "floor" under 5%,
"refrigerator" almost nothing. The machine doesn't *know* the next
word. It just calculates the odds, picks the highest, and prints:
**"Mat."**

▶ **Run Part 3:** `go run ./build-your-own/part3` — the Receptionist,
the Spotlight, the tensor batch, and the machine's first word.

---

## Part 4 — the Generative Leap

Part 4 moves from passive math to active creation, and gives the
robot a personality, a sense of risk, and probably a few delusions.

### The Infinite Mirror

A generative AI doesn't think of a sentence. It's a high-speed
gambler predicting the future one word at a time, trapped in a loop,
feeding its own output back into its input like a snake eating its
own tail:

1. **Predict** one word.
2. **Append** that word to the sentence.
3. **Feed** the new, longer sentence back into the start.
4. **Repeat** until it hits a Stop Token — the AI's version of a
   "Meeting Adjourned" sign.

### The Chaos Knob

How do we stop it saying the same word forever? **Temperature.** The
raw scores pass through a Decision Desk, and the Manager interprets
them according to one number:

- **Low Temperature (0.1) — "The Dictator":** The highest score is
  pushed to nearly 100% and the others are crushed. Safe,
  predictable, incredibly boring.
- **High Temperature (1.2+) — "The Drunk Poet":** The scores are
  squashed together until the gap between the smart choice (*mat*)
  and the crazy choice (*refrigerator*) nearly disappears. Anything
  can happen.

### The Performance Review

When the model predicts "Lava" instead of "Mat," we call in **the
Auditor** — the loss function. The Auditor doesn't just say "you're
wrong"; it calculates exactly how much was lost. Then a **Correction
Memo** — the gradient — travels down the corporate ladder: the
output layer admits it predicted "Lava" with 90% confidence, the
gradient orders the "Lava" weight decreased and the "Mat" weight
increased, and the chain rule passes the memo on to the lower
departments — embeddings, attention — so they can adjust their
filing cabinets too. It's Part 1's blame game, played by a company
that now writes sentences.

### The cast, as code

Part 4 also shows the cast as actual Go types for the first time.
Here is the Worker — one weight, one job:

```go
type Neuron struct {
    Weight float64
}

func (n *Neuron) Predict(input float64) float64 {
    return input * n.Weight
}
```

And his performance review is the whole of Parts 1–3 in three lines
— guess, blame, nudge:

```go
prediction := n.Predict(input)
gradient := 2 * (prediction - target) * input // the blame
n.Weight -= learningRate * gradient           // the adjustment
```

His training task is the simplest job in the company: if the boss
gives him a 1.0, he should return a 1.0.

Above him sit the **Middle Managers** — the hidden layers. They
don't see the raw input and they never speak to the user. Their
entire job is to take raw data, filter out the noise with ReLU, and
pass the vibes up to the executive suite:

```go
rawVibe := inputs[0] * worker.Weight
if rawVibe < 0 {
    outputs[i] = 0 // Silenced!
}
```

A negative vibe never reaches the floor above. The managers are why
it's called a *deep* network — departments living in the dark,
between the workers and the CEO.

One problem remains, and the article ends by naming it: right now
the robot has the memory of a goldfish. Every time the code runs, it
forgets what happened a second ago. The series continues from there
— Part 5 gives the machine a highlighter pen called attention, so it
can look back at the beginning of a sentence while writing the end.
That part lives outside this walkthrough; everything up to it is
here.

▶ **Run Part 4:** `go run ./build-your-own/part4` — one Worker
learning his job, and a floor of managers filtering vibes.

---

## Where this lives in the real engine

Everything you just read is this repository, with the names changed
back:

- The **guess → blame → nudge** loop is training itself:
  `seq2seq/train.go` runs it over sentences, and `tensor`'s
  `Backward` is the memo system that carries the blame through
  however many floors the company has.
- The **Receptionist** is `vocab` plus the embedding tables in `nn` —
  profiles for words, learned instead of hand-written.
- The **Spotlight** grew up into `nn`'s attention: the same dot
  product, asking which words in a sentence deserve each other's
  time.
- **Softmax** is in `tensor`, still turning raw scores into
  percentages that sum to one — the vote that picks each next word.
- The **Infinite Mirror** is `seq2seq`'s prediction loop: predict a
  word, append it, feed it back, stop at the stop token.

For the guided tour of the grown-up company — which file does which
job, and in what order to read them — start at
[`START_HERE.md`](../START_HERE.md). The runnable rungs in
[`examples/`](../examples) climb the same ladder from the engine's
side: one weight learns, a layer learns, words become numbers, and
an encoder-decoder answers.
