// Checks that the browser code reproduces Python exactly on 3,000 sampled 2026 test flights:
// 1) buildFeatures() gives the same 169 features as test_data.csv
// 2) Forest.predict() gives the same probability as scikit-learn
// Run from the repo root after export_demo.py:  node demo/parity_check.mjs
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { Forest, buildFeatures } from "./site/model.js";

import { fileURLToPath } from "node:url";
const dir = fileURLToPath(new URL(".", import.meta.url));
const meta = JSON.parse(readFileSync(dir + "site/data/model.json", "utf8"));
const bin = gunzipSync(readFileSync(dir + "site/data/model.bin.gz"));
const buffer = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
const forest = new Forest(meta, buffer);
const parity = JSON.parse(readFileSync(dir + "parity.json", "utf8"));

if (parity.features.join() !== meta.features.join()) throw new Error("Feature order differs");

let featureMismatches = 0, maxDiff = 0, flipped = 0;
for (const row of parity.rows) {
  const x = buildFeatures(row.input, meta);
  x.forEach((v, j) => {
    if (Math.abs(v - row.features[j]) > 1e-9) {
      if (featureMismatches < 5) console.log("feature mismatch", meta.features[j], v, row.features[j], row.input);
      featureMismatches++;
    }
  });
  const p = forest.predict(x);
  maxDiff = Math.max(maxDiff, Math.abs(p - row.prob));
  if ((p >= meta.threshold) !== (row.prob >= meta.threshold)) flipped++;
}
console.log(`rows ${parity.rows.length} | feature mismatches ${featureMismatches} | ` +
  `max probability difference ${maxDiff.toExponential(2)} | flipped predictions ${flipped}`);
if (featureMismatches || maxDiff > 1e-9 || flipped) process.exit(1);
console.log("PASS: browser model matches Python");
