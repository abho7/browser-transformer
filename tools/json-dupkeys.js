// Fails if a JSON file repeats a key in any object, at any depth (JSON.parse
// silently keeps the last one). A small recursive-descent parser over the text.
//
// usage: node tools/json-dupkeys.js <file.json>

import { readFileSync } from 'node:fs';

export function duplicateKeys(text) {
  let i = 0;
  const dups = [];
  const ws = () => { while (/\s/.test(text[i])) i++; };
  const fail = (m) => { throw new Error(`${m} at offset ${i}`); };
  function string() {
    if (text[i] !== '"') fail('expected string');
    const start = i++;
    while (text[i] !== '"') { if (text[i] === '\\') i++; if (i >= text.length) fail('unterminated string'); i++; }
    i++;
    return JSON.parse(text.slice(start, i));
  }
  function value(path) {
    ws();
    const c = text[i];
    if (c === '{') {
      i++; ws();
      const seen = new Set();
      if (text[i] === '}') { i++; return; }
      for (;;) {
        ws();
        const k = string();
        if (seen.has(k)) dups.push(`${path}.${k}`);
        seen.add(k);
        ws(); if (text[i] !== ':') fail('expected :'); i++;
        value(`${path}.${k}`);
        ws();
        if (text[i] === ',') { i++; continue; }
        if (text[i] === '}') { i++; return; }
        fail('expected , or }');
      }
    } else if (c === '[') {
      i++; ws();
      if (text[i] === ']') { i++; return; }
      for (let n = 0; ; n++) {
        value(`${path}[${n}]`);
        ws();
        if (text[i] === ',') { i++; continue; }
        if (text[i] === ']') { i++; return; }
        fail('expected , or ]');
      }
    } else if (c === '"') string();
    else {
      const m = /^(-?\d+(\.\d+)?([eE][+-]?\d+)?|true|false|null)/.exec(text.slice(i));
      if (!m) fail('unexpected token');
      i += m[0].length;
    }
  }
  value('$');
  ws();
  if (i !== text.length) fail('trailing text');
  JSON.parse(text); // and the standard parser must agree it is valid
  return dups;
}

if (process.argv[1] === new URL(import.meta.url).pathname) {
  const dups = duplicateKeys(readFileSync(process.argv[2], 'utf8'));
  console.log(`${process.argv[2]}: ${dups.length} duplicate keys${dups.length ? ': ' + dups.join(', ') : ''}`);
  process.exit(dups.length ? 1 : 0);
}
