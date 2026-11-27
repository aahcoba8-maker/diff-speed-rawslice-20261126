// diff-speed v3's driver: the harness runs `node /bot/main.ts` (node22).
// It reads /input/cases.json as raw bytes, answers the whole file in one
// WASM call (runAll from solve.js — the module scans the JSON, diffs each
// case alone on its raw spans, and serialises the answers, so JS never
// pays JSON.parse or JSON.stringify), and writes /output/answers.json.
// Outside a container MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR stand in
// for /input and /output.
//
// Note: this driver deliberately does NOT set
// --no-incremental-marking. The house baseline runs with it, but on
// this entry (one large WASM call that grows memory to tens of MB) the
// flag costs ~2.4x on the single call (measured: runAll ~350ms wall
// with it, ~145ms without, fresh process). The rules let an entry tune
// V8's flags; the fastest tuning here is the default.
// SPDX-License-Identifier: MIT

import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

/** solve.js, imported by its URL (a .js module carries no types). */
const { runAll } = (await import(new URL('./solve.js', import.meta.url).href)) as {
  runAll: (bytes: Uint8Array) => Uint8Array;
};

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const bytes = readFileSync(join(INPUT_DIR, 'cases.json'));
writeFileSync(join(OUTPUT_DIR, 'answers.json'), runAll(bytes));
