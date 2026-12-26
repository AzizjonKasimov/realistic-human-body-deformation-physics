// Plays one of the game's random fights in the browser build of
// src/bin/fight_digest.rs, in Node, whose engine is Chrome's and Edge's, and prints
// its fingerprint and how many milliseconds a step took, as the native program does
// (tools/parity.ps1 sets the two side by side):
//   node tools/fight_digest.mjs target/wasm32-unknown-unknown/release/fight_digest.wasm SEED STEPS
import { readFileSync } from "node:fs";

const [file, seed, steps] = [process.argv[2], Number(process.argv[3]), Number(process.argv[4])];
const module = new WebAssembly.Module(readFileSync(file));
// The library asks for a window's and a sound's functions, which a fight never calls.
const imports = {};
for (const { module: from, name, kind } of WebAssembly.Module.imports(module)) {
  if (kind !== "function") {
    throw new Error(`the module asks for ${kind} ${from}.${name}`);
  }
  (imports[from] ??= {})[name] = () => {
    throw new Error(`the fight called ${from}.${name}`);
  };
}
const { fight_digest } = new WebAssembly.Instance(module, imports).exports;
fight_digest(seed, 0);
const begun = performance.now();
const digest = BigInt.asUintN(64, fight_digest(seed, steps));
const ms = (performance.now() - begun) / Math.max(steps, 1);
console.log(`${digest.toString(16).padStart(16, "0")} ${ms.toFixed(3)}`);
