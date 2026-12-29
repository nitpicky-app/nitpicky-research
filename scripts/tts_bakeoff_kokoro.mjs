// Times and renders Kokoro-82M through kokoro-js in Node (CPU), the same package the extension bundles.
// Usage: node scripts/tts_bakeoff_kokoro.mjs <nodeDir> <modelsDir> <dtype: q8|fp16|fp32> <pieces.json> <rawDir> <out.json> [threads=4]
import { writeFileSync, mkdirSync } from "node:fs";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { join } from "node:path";
const [nodeDir, modelsDir, dtype, piecesFile, rawDir, outFile, threadsArg] = process.argv.slice(2);
const threads = Number(threadsArg || 4);
const imp = (p) => import(pathToFileURL(join(nodeDir, "node_modules", p)).href);
const startedAt = performance.now() - process.uptime() * 1000; // process start, so cold start includes Node and module loading
const now = () => (performance.now() - startedAt) / 1000;

// onnxruntime-node has no thread setting reachable from kokoro-js, so every session it makes gets 4 intra-op threads.
const ortModule = await imp("onnxruntime-node/dist/index.js");
const ort = ortModule.default ?? ortModule;
const create = ort.InferenceSession.create.bind(ort.InferenceSession);
ort.InferenceSession.create = (src, opts = {}) => create(src, { ...opts, intraOpNumThreads: threads, interOpNumThreads: 1 });

const { env } = await imp("@huggingface/transformers/dist/transformers.node.mjs").catch(() => imp("@huggingface/transformers/dist/transformers.js"));
env.localModelPath = modelsDir; env.allowRemoteModels = false;
const { KokoroTTS } = await imp("kokoro-js/dist/kokoro.js");

const passages = JSON.parse(readFileSync(piecesFile, "utf8"));
const VOICE = "af_heart";
const tts = await KokoroTTS.from_pretrained("kokoro", { dtype, device: "cpu" });
const loadS = now();
const gen = async (text) => { const t = performance.now(); const a = await tts.generate(text, { voice: VOICE }); return { audio: a.audio, dt: (performance.now() - t) / 1000, sr: a.sampling_rate }; };

function wavFloat32(samples, sr) {
  const b = Buffer.alloc(44 + samples.length * 4);
  b.write("RIFF", 0); b.writeUInt32LE(36 + samples.length * 4, 4); b.write("WAVEfmt ", 8);
  b.writeUInt32LE(16, 16); b.writeUInt16LE(3, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(sr, 24);
  b.writeUInt32LE(sr * 4, 28); b.writeUInt16LE(4, 32); b.writeUInt16LE(32, 34); b.write("data", 36); b.writeUInt32LE(samples.length * 4, 40);
  Buffer.from(samples.buffer, samples.byteOffset, samples.byteLength).copy(b, 44);
  return b;
}

// Cold: first audio of passage 1, as the product plays it (the first piece), counted from process start.
const first = await gen(passages[0].pieces[0]);
const coldStartS = now();
await gen("A short warm-up sentence for the voice."); // so the timed runs below are warm

mkdirSync(rawDir, { recursive: true });
const rows = [];
for (const p of passages) {
  const chunk = await gen(p.chunk);                 // tiny first chunk
  const parts = [], t0 = performance.now();
  let ttfa = null;
  for (const piece of p.pieces) {                   // the product's way: piece after piece
    const r = await gen(piece);
    if (ttfa === null) ttfa = (performance.now() - t0) / 1000;
    parts.push(r.audio);
  }
  const genTotal = (performance.now() - t0) / 1000;
  const all = new Float32Array(parts.reduce((n, a) => n + a.length, 0));
  let o = 0; for (const a of parts) { all.set(a, o); o += a.length; }
  const audioS = all.length / 24000;
  writeFileSync(join(rawDir, `${p.id}.wav`), wavFloat32(all, 24000));
  rows.push({ id: p.id, audio_s: audioS, gen_total_s: genTotal, rtf: genTotal / audioS, ttfa_passage_s: ttfa, ttfa_chunk_s: chunk.dt, chunk_audio_s: chunk.audio.length / 24000 });
  console.log(p.id, audioS.toFixed(2), "s audio, rtf", (genTotal / audioS).toFixed(3), "ttfa", ttfa.toFixed(3), "chunk", chunk.dt.toFixed(3));
}
const peakMb = process.resourceUsage().maxRSS / 1024; // KB on every platform; peak working set on Windows
writeFileSync(outFile, JSON.stringify({ system: `kokoro-${dtype}`, voice: VOICE, threads, load_s: loadS, cold_start_s: coldStartS, cold_first_piece_s: first.dt, peak_rss_mb: peakMb, passages: rows }, null, 1));
console.log("done", dtype, "cold", coldStartS.toFixed(2), "peak MB", peakMb.toFixed(0));
