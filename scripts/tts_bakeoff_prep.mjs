// Splits each bake-off passage the way the product does (extension/public/writing-tools.js speechPieces) and picks a tiny first chunk.
// Usage: node scripts/tts_bakeoff_prep.mjs <passages.jsonl> <out.json>
import { readFileSync, writeFileSync } from "node:fs";
import vm from "node:vm";
import { execFileSync } from "node:child_process";
const [passagesFile, outFile] = process.argv.slice(2);
const ctx = vm.createContext({ Intl, console }); ctx.globalThis = ctx;
// The committed version, so the pieces are what the product does today and stay fixed while that file is being edited.
vm.runInContext(execFileSync("git", ["show", "HEAD:extension/public/writing-tools.js"], { encoding: "utf8", maxBuffer: 1 << 26 }), ctx);
const { speechPieces } = ctx.NitpickyTools;

// First clause, at least 2 and at most 8 words; cut at 8 gets a comma so the voice doesn't end on a falling sentence tone.
function tinyChunk(text) {
  const words = text.split(/\s+/);
  const out = [];
  for (const w of words) {
    out.push(w);
    if (out.length >= 2 && /[,;:!?]["”']?$/.test(w)) return out.join(" ");
    if (out.length === 8) return out.join(" ") + ",";
  }
  return out.join(" ");
}
const rows = readFileSync(passagesFile, "utf8").trim().split("\n").map((l) => JSON.parse(l));
// The product's splitter cuts after "Mr." and "Dr." (Intl.Segmenter); the bake-off joins those back so it judges the voices, not the splitter.
const TITLE = /\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs)\.$/;
function joinTitles(pieces) {
  const out = [];
  for (const p of pieces) { if (out.length && TITLE.test(out.at(-1))) out[out.length - 1] += " " + p; else out.push(p); }
  return out;
}
const out = rows.map(({ id, text }) => {
  const product_pieces = speechPieces(text), pieces = joinTitles(product_pieces);
  return { id, text, product_pieces, pieces, chunk: tinyChunk(pieces[0]) };
});
writeFileSync(outFile, JSON.stringify(out, null, 1));
for (const r of out) console.log(r.id, r.pieces.length, JSON.stringify(r.chunk));
