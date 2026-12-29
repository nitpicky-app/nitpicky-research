#!/usr/bin/env bash
# Runs all five systems one after another (one process each, 4 threads) so timings are comparable. Leave the machine alone while it runs.
# Needs data/tts-bakeoff/{node,venv,models,chatterbox-conds-q8.npz} (see scripts/tts_bakeoff_*.py|mjs).
set -e
cd "$(dirname "$0")/.."
B=$PWD/data/tts-bakeoff; PY=$B/venv/Scripts/python.exe; OUT=runs/tts-parts
mkdir -p $OUT
node scripts/tts_bakeoff_prep.mjs eval_sets/tts-passages.jsonl $B/pieces.json > /dev/null
# Other programs share this machine, and the numbers swing by 2x with their load: wait (up to 5 minutes) until the total load is low.
quiet() {
  for i in $(seq 60); do
    load=$(powershell.exe -NoProfile -Command "[int](Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 2 -MaxSamples 2 | % { \$_.CounterSamples.CookedValue } | Measure-Object -Maximum).Maximum" | tr -d '\r')
    [ "$load" -lt 15 ] && return; sleep 3
  done
}
for d in q8 fp16 fp32; do
  quiet
  rm -rf $B/raw/kokoro-$d
  node scripts/tts_bakeoff_kokoro.mjs $B/node $B/models $d $B/pieces.json $B/raw/kokoro-$d $OUT/kokoro-$d.json 4
done
quiet
rm -rf $B/raw/pocket-tts
$PY scripts/tts_bakeoff_pocket.py $B/hf-cache $B/pieces.json $B/raw/pocket-tts $OUT/pocket-tts.json jane 4
quiet
rm -rf $B/raw/chatterbox
$PY scripts/tts_bakeoff_chatterbox.py run $B/models/chatterbox $B/chatterbox-conds-q8.npz $B/pieces.json $B/raw/chatterbox $OUT/chatterbox.json q4/q8 4 1
echo ALL DONE
