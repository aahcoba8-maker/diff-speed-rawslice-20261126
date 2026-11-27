# diff-speed v3 — raw-slice JSON in WASM

[![make.fun](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/aahcoba8-maker/diff-speed-rawslice-20261126/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/aahcoba8-maker/diff-speed-rawslice-20261126/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126)

A fast drop-in for [makefun-diff 1.0.0](https://make.fun/bounty/diff-speed-01-run-20261126), written for the [Diff two texts faster](https://make.fun/bounty/diff-speed-01-run-20261126) bounty. It answers every case byte-identically to makefun-diff, at a fraction of its CPU time.

## How it works

The whole pipeline runs in a small Rust module (`src/lib.rs`, MIT) compiled to WebAssembly and embedded in `solve.js` as base64 — no install step, no files read at runtime, Node 22 only. JavaScript never parses or serialises JSON: `main.ts` reads `/input/cases.json` as raw bytes, hands them to the module, and writes the module's output bytes straight to `/output/answers.json`. That removes the `JSON.parse` of the 8.5 MB input and the `JSON.stringify` of the ~2 MB answers, which together cost roughly half of a pure-JS entry's time.

Inside the module, a hand-written JSON scanner walks the raw bytes (SWAR strides, no decoding, no allocation) and records the raw span of each case's `old` and `new` strings. The diff then works on those raw spans, never on decoded strings:

1. Each text is cut into lines over its raw span (a line ends at the two-byte escape `\n`, or the six-byte `\u000A`; a `\r` stays part of its line; a last line without a newline is a line too). Two lines are equal exactly when their raw slices are equal — JSON escaping is injective and the writer is deterministic, so raw-slice equality is string equality.
2. The longest common prefix is kept, then the longest common suffix of what is left.
3. The middle is split at certified unique-line anchors: a line occurring exactly once in each middle slice, taken in their longest increasing subsequence, kept only where it lies in a run of three or more consecutive anchors on one diagonal, with a 2× run-length jump guard against moved blocks.
4. Every segment between anchors is solved with the exact Myers greedy — furthest reach per diagonal, deletion wins ties, no edge pruning, snakes followed to the end.
5. The patch writer reproduces makefun-diff's format byte for byte (header, hunks with three lines of context, deletions before insertions per run, a bare last line written with a newline and a `%` line) — emitting each line's raw slice verbatim, so no re-escaping is ever paid.

`run(input)` is still exported as a drop-in (it takes `{ old, new }`, diffs them through the same core, and returns the patch string). The batch path `runAll(bytes)` is what `main.ts` uses: one call answers the whole file. No state crosses cases — the module's heap is reset between cases, and each case is answered alone.

## Files

- `solve.js` — the entry: `run(input)` returns makefun-diff's patch for `{ old, new }`, and `runAll(bytes)` answers a whole `cases.json` file in one WASM call. The WASM module is embedded as base64; `src/lib.rs` is the source it was compiled from.
- `main.ts` — the driver: reads `/input/cases.json` as bytes, answers it with `runAll`, writes `/output/answers.json`.
- `src/lib.rs` — the Rust source of the WASM module (no_std, one growable heap, deterministic: one fixed hash, no randomness, no I/O).

## Building the WASM (reproducing `solve.js`)

```sh
rustc --edition 2021 -O --target wasm32-unknown-unknown --crate-type cdylib \
  -C opt-level=3 -C lto=fat -C codegen-units=1 -C target-feature=+simd128 \
  src/lib.rs -o diff.wasm
# then embed diff.wasm as base64 into solve.js, replacing __WASM_B64__
```

## License

MIT — see [LICENSE](LICENSE).
