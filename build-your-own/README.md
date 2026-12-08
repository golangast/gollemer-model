# Build your own

The tour (START_HERE.md) teaches you to *read* the engine.
This track teaches you to *build* one — a tiny one, with your
own hands, one small program at a time. Each step is a
complete program you type yourself, in plain Go with nothing
imported beyond the standard library. No step uses the real
engine; the box in step 1 is yours, not `tensor`'s.

Say the honest part first: the engine you build here will be
small and slow, and that is the point. The real engine is
what happens after twenty more steps like these — batching,
speed, and machinery for problems bigger than a screenful.
Small and yours beats large and mysterious: every line in
these steps is a line you can explain.

## How to use a step

1. **Type it.** Not copy-paste — typing is where the learning
   happens. Each step is small enough for one sitting.
2. **Run it.** The command is at the top of the file. The
   output should match what the comments say it will do.
3. **Break it the way it suggests.** Each step names one or
   two changes to try, and tells you what should happen.
   Learning what a change breaks is learning what the code
   was doing.

## The steps

- **Step 0 — one number learns.** One weight, one bias, one
  target: guess, blame, nudge, worked out by hand.
  `go run ./build-your-own/step00_one_number_learns`
- **Step 1 — a box of numbers.** Your own tiny tensor: data,
  a shape, adding, multiplying, printing.
  `go run ./build-your-own/step01_a_box_of_numbers`

The track continues in the same shape: the box learns to
remember (step 2), then a layer, words as numbers, and at
the end a small model built entirely from your own pieces.
