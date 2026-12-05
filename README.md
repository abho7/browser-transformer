# browser-transformer

This project trains a small language model, 1,025,355 parameters, that learns to predict English text
one character at a time, entirely inside a web browser on the computer's graphics chip. It uses no
machine-learning library: the gradients and GPU code come from a tensor compiler I wrote myself, the memory
planning and training loop are written in this project, and the work was checked against a slow but exact
float64 reference at each stage. On part of the book it never trained on, it scores a loss of 1.560
nats per character, against 2.414 for a simple baseline that only looks at the previous character
(lower is better); it is a small model trained on one book, and the text it generates is still rough.

Every figure in this README is read from a file the code writes in `results/`.

**Live demo: <https://abho7.github.io/browser-transformer/>.** It needs WebGPU and has been checked only in
Chrome on one Apple GPU. If the page says WebGPU is unavailable, use a recent desktop Chrome or Edge and
check `chrome://gpu`. On other GPUs, training losses may differ in the last digits, and greedy text may differ
where the top two characters are close in probability; the figures in this README come from the one machine
they were measured on. Training requests at least 470 MB of GPU buffers at batch 16 (the forward and
backward pass alone, measured in M2); on a weaker GPU, use Load and Generate instead of Train. Before
publishing, the files were checked locally as Pages serves them (`results/pages.json`). Text the app
generated is under [Samples](#samples).

## How it works

```mermaid
flowchart LR
  Text[Alice text] --> Split[Train val test split]
  Split --> Model[Model graph]
  Model --> Compiler[Tensor compiler]
  Compiler --> Kernels[GPU kernels]
  Compiler --> Ref[Float64 reference]
  Kernels --> Train[Training in browser]
  Train --> Ckpt[Checkpoint]
  Ckpt --> App[Generate text]
  Ref --> Checks[Checks]
  Kernels --> Checks
  Train --> Checks
```

- **Alice text:** *Alice's Adventures in Wonderland* (Project Gutenberg, public domain), as characters.
- **Train val test split:** the book is cut into a training part, a validation part used to choose
  the checkpoint, and a test part used once at the end.
- **Model graph:** a small transformer, written as a graph of tensor operations.
- **Tensor compiler:** my compiler turns the graph into its gradients, and into GPU kernels or an exact
  float64 interpreter.
- **GPU kernels and training in browser:** WebGPU runs the kernels in the page, with a planned reuse of
  GPU memory and the Adam optimizer.
- **Checkpoint and generate text:** the chosen weights are saved, checked by SHA-256 on loading, and used
  to generate text one character at a time.
- **Checks:** the GPU results are compared with the float64 reference, at each milestone.

Autodiff and kernels come from my own tensor compiler,
[tensor-compiler-webgpu](https://github.com/abho7/tensor-compiler-webgpu), copied into
`vendor/` at a pinned commit with a SHA-256 per file (`vendor/MANIFEST.json`). No ML
libraries are used anywhere, including for offline checks: the compiler's float64
interpreter is the reference the GPU results are checked against.

## What I verified and how

| milestone | question | compared against | checks passed |
|---|---|---|---|
| M0 | Is the copied compiler exactly the pinned version? | the pinned commit, file by file (SHA-256) | checked by `npm run vendor:check` |
| M1 | Is the model built correctly? | the compiler's own earlier model (bit for bit), finite differences, a test that no position sees the future | 4 of 4 |
| M2 | Does the GPU compute the same as the exact reference, while reusing memory? | the float64 interpreter, kernel by kernel; the same graph without memory reuse | 5 of 5 |
| M3 | Does training on the GPU work, and does the model beat simple baselines? | an independent plain-JavaScript optimizer, float64 evaluation, unigram and bigram baselines on text never trained on | 8 of 9 under the original rules; 9 of 9 with amendment 1 |
| M4 | Does the browser app train and generate exactly as checked? | M3's training run loss by loss, float64 generation | 7 of 7 |

- **The rules came first.** Each milestone's pass rules were written down before its runs and, from M2 on,
  locked by SHA-256; a rule is never edited after locking.
- **Checks were shown to be able to fail.** 24 of the 25 checks were also run against a deliberately
  broken version, declared in advance, recorded next to the result in `results/`.
- **One check failed, and is reported.** M3's D4 failed under its original rule, which asked float32 for more
  precision than it can store. A dated amendment, written after the failure and before the re-run, replaced the
  rule; D4 passed under it. The failed run is kept (`results/m3-d4.json`).

## Results in detail

### M3: training and the test result

**Test loss of the selected model: 1.560 nats per character**, on 7,168 test targets, evaluated once, after the selection was committed (bbb8a72).

| on the same test targets | loss | model ahead by | 95% bootstrap interval |
|---|---|---|---|
| this model | 1.560 | | |
| bigram baseline | 2.414 | 0.855 | 0.800 to 0.906 |
| unigram baseline | 3.137 | 1.578 | 1.502 to 1.654 |

Selected checkpoint: training windows 1.213, validation 1.429, test 1.560. Checks passed: D1, D2, D3, D5, D6, D7, D8, D9; D4 failed under the original criteria and passed under amendment 1.

From `results/m3-test.json`, generated by `tools/readme-m3.js` and checked by
`test/m3.test.js`, like the table below.

#### How the checkpoint was chosen: validation only

Three training runs of 4000 steps at batch 16, one per peak learning rate, one seed each.
Validation loss (nats per character) from `results/m3-selection.json`; the selection was
committed before the test slice was evaluated.

| peak lr | val @1000 | val @2000 | val @3000 | val @4000 | best (step) |
|---|---|---|---|---|---|
| 0.0005 | 1.799 | 1.528 | 1.455 | 1.435 | 1.429 (step 3750) |
| 0.001 | 1.601 | 1.436 | 1.563 | 1.703 | 1.436 (step 2000) |
| 0.002 | 1.467 | 1.619 | 2.229 | 2.730 | 1.467 (step 1000) |

Selected: peak 0.0005, step 3750; validation 1.429, training windows 1.213 (nats per character). Baselines on validation: unigram 3.200, bigram 2.411 (k = 0.1). Median time per training step: 58.4 ms.

### M4: the browser app

`web/app.html` trains the model live on WebGPU with a loss plot, and generates text from the
committed checkpoint or the live model, greedily or by temperature sampling. All seven checks
fixed in advance passed, each with a deliberately broken version that the check caught. From
`results/m4.json` and `results/m4-app.json`, generated by `tools/readme-m4.js` and checked by
`test/m4.test.js`, like the samples below.

| check | what | outcome | measured | deliberately broken version |
|---|---|---|---|---|
| E1 | live training in the app matches M3's run, loss by loss | pass | 0 of 4,000 losses differ | 10× learning rate: first differs at step 1; reused batch from step 2,500: first differs at step 2,500 |
| E2 | greedy generation against the float64 interpreter | pass | 600 steps; largest logit difference 4.0e-6; 0 disagreements; smallest top-two margin 0.0019 | reading row n, and a window one character late: both caught |
| E3 | temperature sampling against the float64 interpreter | pass | 200 steps; 0 mismatches; closest draw 3.2e-4 from a boundary | no softmax normalisation: 41 mismatches; temperature multiplied: 60 |
| E4 | the filler before a short prompt does not change the next character | pass | 0 values differ (4 context lengths, 4 fillers) | no mask: 900 differ; mask one step ahead: 900 |
| E5 | the plot is handed every loss, unaltered | pass | 0 missing or differing points | moving average: 3,999; every 10th dropped: 3,991 |
| E6 | the checkpoint is loaded only if its SHA-256 matches | pass | committed copy loads: yes; copy with one byte changed loads: no | hash check skipped: the altered copy loads (caught) |
| E7 | no request leaves the page's origin | pass | 0 of 32 requests external | stylesheet from another origin: 1 external request seen |

The live run in the app ended at training loss 1.152 and validation 1.435 (step 4,000). Median time per training step in the app: 61.5 ms (58.4 ms in the M3 harness). Greedy generation: 145 characters per second.

#### Samples

The four generations declared in `results/m4-criteria.json` before any M4 code ran, from the
committed checkpoint, 200 characters each. Each is the first output, exactly as produced; none
was regenerated or chosen from several.

**greedy-short** (illustrative, not selected). Prompt: "Alice ", training text, may be memorized. Decoding: greedy.

```
was the same of the thought the three was a large
the time when she had never the same and said the other was the same
the words and the same to the sea, and the same to the sea, and the same
to the s
```

**greedy-exact128** (illustrative, not selected). Prompt: characters [20000, 20128) of the text, training text, may be memorized. Decoding: greedy.

```
e Mock Turtle ready to
see it was a little way off, and she was she had not one of the the
before, and the same to the self her head of the self of the
baby and something to her head of the words and 
```

**greedy-long300** (illustrative, not selected). Prompt: characters [131000, 131300) of the text, validation text, not trained on. Decoding: greedy.

```
d in a the wood her head of the words and the same to the sea,
“I don’t take to see it was a little with the same to the sea, and the
book of the words and the same to the self the same to the sea, an
```

**sample-short-t0.8-seed1** (illustrative, not selected). Prompt: "Alice ", training text, may be memorized. Decoding: temperature 0.8, uniform draws from the vendored Rng with seed 1.

```
said.

“I’m a did round that it there cook remally your with you.”

“They was live and dish to be could fort,” said the Mock Turtle.

“I don’t bat,” said the Mock Turtle, “I’m see, you know the seezin
```

## Status and milestones

| milestone | what | status |
|---|---|---|
| M0 | compiler copied at a pinned commit, hashes and its own tests checked | done |
| M1 | configurable model, checked in float64 (criteria fixed in advance in `results/m1-criteria.json`) | done |
| M2 | GPU forward and backward at full size, with buffer reuse (criteria locked by hash in `results/m2-criteria.json`) | done |
| M3 | training on the GPU against unigram and bigram baselines (criteria in `results/m3-criteria.json`, one amendment) | done |
| M4 | browser app: live training, loss plot and generation (criteria locked by hash in `results/m4-criteria.json`) | done |

## Running it

```
npm test                 # this repo's tests and the vendored compiler's own tests
npm run vendor:check     # compare vendor/ with the pinned commit (needs a clone in ../_ref)
node tools/m1.js         # M1's float64 checks
node tools/m2.js cpu     # M2's CPU checks (buffer plan verifier, emulated plan)
node tools/m2-gpu.js probe --profile <empty dir>   # record the WebGPU adapter (headless Chrome)
node tools/m2-gpu.js run --profile <empty dir>     # M2's GPU checks
node tools/m2.js combine # apply M2's locked thresholds, write results/m2.json
node tools/m3.js cpu     # M3's CPU checks (split, baselines on validation, clipping)
node tools/m3-gpu.js d4a1|d5|d6|train --profile <empty dir>   # M3's GPU checks and training
node tools/m3.js checks  # apply M3's locked thresholds (and amendment 1)
node tools/m3.js select  # the validation-only selection, results/m3-selection.json
node tools/m3-test.js --profile <empty dir>   # the one test evaluation (refuses to run twice)
caffeinate -i -m node tools/m4.js --profile <empty dir>   # M4: the app's checks and screenshots (refuses to run twice)
node tools/pages-check.js --profile <empty dir>   # the GitHub Pages checks, run locally (refuses to run twice)
```

## Limitations

### Data and evaluation

- **Overfitting is expected.** The training text is one short book (*Alice's Adventures in
  Wonderland*, Project Gutenberg, public domain), and the model has about a million
  parameters; the gap between training and validation loss will be reported as measured.
- **The vocabulary is taken from the whole text**, validation part included, as in milestone
  3b; `results/data.json` records how many characters occur only in the validation part.
- **The selection is noisy.** One run per learning rate with one seed; the selected
  checkpoint is ahead of the next-best on validation by a margin a different seed could
  reverse.
- **The model overfits.** Validation loss reaches its minimum and then rises while training
  loss keeps falling, sooner at higher learning rates (the table above); the selected
  checkpoint's training-window loss is below its validation loss.
- **Test loss is higher than validation loss**, by 0.130 nats. Two possible reasons,
  neither tested: the selection took the lowest of 48 validation measurements, which makes the
  validation figure optimistic; and the test slice is the end of the book, a different stretch of text.
- **One book, one seed.** Every result is on *Alice's Adventures in Wonderland*: 7,168 test targets
  and one seed per learning rate. It says nothing about other text, or about how much results vary between seeds.

### Verification and hardware

- **No independent oracle.** With no ML library allowed, the reference is the compiler's own
  float64 interpreter. Its link to PyTorch is indirect: the compiler checked it against
  PyTorch in its milestones 1 to 3b, and M1 here must reproduce milestone 3b's model bitwise.
- **GPU checks are node-local.** Following the compiler's milestone 3b (revision R3), each
  kernel is judged on reference inputs at its own float32 budget; this cannot see error
  accumulating across ops.
- **Gradients are checked against finite differences only at a tiny size.** At the full size
  they rest on the same model code and on the bitwise match with milestone 3b's model at its
  size; a full-size finite-difference check would be too slow on the float64 interpreter.
- **Causality is checked by example, not proved.** Changing one future character left every earlier
  output unchanged, bit for bit, at initialisation (M1's C3) and on the selected trained model (M3's D8),
  at positions 1, 40, 77 and 127 of one training window, on the float64 interpreter. In the app (M4's E4),
  on the GPU, the filler after a prompt did not change the row the next character is read from, at context
  lengths 6, 40, 100 and 127 with 4 fillers. Not covered: other positions, windows and
  prompts, and the full future-character test on the GPU.
- **Memory is bytes requested, not bytes resident.** WebGPU does not report what the driver
  actually uses; the M2 memory figures count the sizes passed to `createBuffer`.
- **The memory check counts through the runner's own counter.** It shows that the runner
  created exactly the planned buffers, not that the driver uses less memory; a buffer created
  outside the counter would not be seen.
- **The planner sabotages in M2 corrupt every value.** Once a released buffer's NaN is read it
  spreads to every output, so these sabotages prove the bitwise checks can fail, not that they
  would catch a subtle error.
- **M2 checks one step at initialisation.** The node-local check covers every kernel of one
  forward and backward pass at one batch size, before any training; the larger batch is
  checked only bitwise against its own unplanned run.
- **D4 failed under M3's original criteria.** D4 compares each GPU training step with an
  independent plain-JavaScript Adam. Its locked per-tensor tolerance on the update was finer
  than float32 can store when small updates are written into parameters near 1.0, so it
  failed (`results/m3-d4.json`, kept unchanged). Amendment 1
  (`results/m3-amendment-2026-12-02-1.json`) was written after seeing that failure and
  replaced the tolerance with a per-element bound derived from float32 spacing and the WGSL
  accuracy figures; D4 passed under it (`results/m3-d4-amendment-1.json`). The amended bound
  is tight by construction: correct float32 rounding uses almost all of it.
- **One GPU, one browser.** Every GPU result so far comes from one adapter in headless Chrome:
  Apple GPU via Metal; Chrome reports no device name, the chip model comes from
  system_profiler (`results/m2-adapter.json`). Bitwise agreement between runs held there; other
  GPUs or browsers may order floating-point work differently.
- **The computer slept during one check.** The Mac slept while D5 ran. D5 completed every
  step and its values are unaffected, but its recorded duration is not meaningful
  (`results/m3-run-notes.json`); later runs used `caffeinate` to prevent idle sleep.

### The browser app

- **The generated text is poor.** Greedy decoding falls into loops and sampling produces
  words that are not English. Nothing in M4 measures text quality; the samples are shown
  only to show what the model does.
- **The screenshots are not a test.** They were looked at, not checked. The plot check (E5)
  checks the series handed to the drawing code, not the pixels drawn; the generated text in
  the screenshot was put there by the check code calling the same `generate()` as the
  button, not by a click.
- **The checks share the model graph with the app.** E2 and E3 compare the GPU with the
  float64 interpreter running the same model definition, so they test the GPU kernels and
  the generation code, not the model definition itself (M1 checked that).
- **E1's learning-rate sabotage first differs at step 1, not step 0.** Step 0's loss is computed
  before any update, so no learning-rate error can change it.

## Licence

MIT (`LICENSE`). The vendored compiler in `vendor/tensor-compiler-webgpu/` keeps its own MIT licence
(`vendor/tensor-compiler-webgpu/LICENSE`). The text of *Alice's Adventures in Wonderland* is in the public domain.
