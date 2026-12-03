# browser-transformer

In progress. The goal is a ~1M-parameter character-level transformer trained in the
browser on WebGPU. Autodiff and kernels come from my own tensor compiler,
[tensor-compiler-webgpu](https://github.com/abho7/tensor-compiler-webgpu), copied into
`vendor/` at a pinned commit with a SHA-256 per file (`vendor/MANIFEST.json`). No ML
libraries are used anywhere, including for offline checks: the compiler's float64
interpreter is the reference every GPU result is checked against.

Every figure in this README is read from a file the code writes in `results/`.

## Status

| milestone | what | status |
|---|---|---|
| M0 | compiler copied at a pinned commit, hashes and its own tests checked | done |
| M1 | configurable model, checked in float64 (criteria fixed in advance in `results/m1-criteria.json`) | in review |
| M2 | GPU forward and backward at full size, with buffer reuse | not started |
| M3 | training on the GPU against unigram and bigram baselines | not started |
| M4 | browser app: live training and generation | not started |

## Running it

```
npm test                 # this repo's tests and the vendored compiler's own tests
npm run vendor:check     # compare vendor/ with the pinned commit (needs a clone in ../_ref)
```

## Limitations

- **Overfitting is expected.** The training text is one short book (*Alice's Adventures in
  Wonderland*, Project Gutenberg, public domain), and the model has about a million
  parameters; the gap between training and validation loss will be reported as measured.
- **No independent oracle.** With no ML library allowed, the reference is the compiler's own
  float64 interpreter. Its link to PyTorch is indirect: the compiler checked it against
  PyTorch in its milestones 1 to 3b, and M1 here must reproduce milestone 3b's model bitwise.
- **GPU checks are node-local.** Following the compiler's milestone 3b (revision R3), each
  kernel is judged on reference inputs at its own float32 budget; this cannot see error
  accumulating across ops.
- **Gradients are checked against finite differences only at a tiny size.** At the full size
  they rest on the same model code and on the bitwise match with milestone 3b's model at its
  size; a full-size finite-difference check would be too slow on the float64 interpreter.
- **Causality has so far been checked only at initialisation**, not on a trained model.
- **The vocabulary is taken from the whole text**, validation part included, as in milestone
  3b; `results/data.json` records how many characters occur only in the validation part.
