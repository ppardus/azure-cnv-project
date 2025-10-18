#!/usr/bin/env bash
set -euo pipefail
AUDIO_IN="${1:-input.wav}"
CONSENT="${2:-consent.wav}"
OUTDIR="work"

mkdir -p "$OUTDIR/segments"

# 1) Segment
python tools/segment_audio.py --in "$AUDIO_IN" --out-dir "$OUTDIR/segments"

# 2) Transcribe (no manual transcript needed)
python tools/transcribe_segments.py --segments-dir "$OUTDIR/segments" --out-csv "$OUTDIR/transcript.csv"

# 3) Build dataset
python tools/build_dataset.py --segments-dir "$OUTDIR/segments" --transcript "$OUTDIR/transcript.csv" --consent "$CONSENT" --out-dir dataset

# 4) Upload + CNV train + deploy + synth (falls back to Studio if gated)
python tools/cnv_pipeline.py --dataset-dir dataset --text "Hello from my newly trained voice!" --out out.mp3
