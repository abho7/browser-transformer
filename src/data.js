// The text as tokens, and batches as one-hot arrays. Pure functions, so the
// browser and Node run the same code; reading the file is the caller's job.

/** Characters in code-point order over the whole text, the text as ids, and the train/validation split. */
export function encodeText(text, trainFraction = 0.9) {
  const chars = [...text];
  const vocab = [...new Set(chars)].sort((a, b) => a.codePointAt(0) - b.codePointAt(0));
  const index = new Map(vocab.map((c, i) => [c, i]));
  const ids = chars.map((c) => index.get(c));
  const nTrain = Math.floor(trainFraction * ids.length);
  return { vocab, ids, nTrain };
}

/** Windows of T + 1 tokens starting at each offset. */
export const windows = (ids, offsets, T) => offsets.map((o) => ids.slice(o, o + T + 1));

/** One-hot inputs and next-token targets for T + 1 token sequences: x, y as [B·T, V]. */
export function encodeBatch(seqs, V, T) {
  const x = new Float64Array(seqs.length * T * V), y = new Float64Array(seqs.length * T * V);
  seqs.forEach((s, b) => {
    if (s.length !== T + 1) throw new Error(`sequence ${b} has ${s.length} tokens, expected ${T + 1}`);
    for (let t = 0; t < T; t++) {
      x[(b * T + t) * V + s[t]] = 1;
      y[(b * T + t) * V + s[t + 1]] = 1;
    }
  });
  return { x, y };
}
