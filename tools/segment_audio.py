import argparse, os
from pathlib import Path
from pydub import AudioSegment, silence

def segment(in_wav, out_dir, min_ms=500, silence_thresh_db=-35, keep_silence=150, target_ms=(3000,10000)):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    audio = AudioSegment.from_file(in_wav)
    # First pass: coarse silence-based chunks
    chunks = silence.split_on_silence(audio, min_silence_len=min_ms, silence_thresh=silence_thresh_db, keep_silence=keep_silence)
    utter_paths = []
    idx = 1
    for ch in chunks:
        # enforce 3–10s window by slicing/merging
        start = 0
        while start < len(ch):
            end = min(start+target_ms[1], len(ch))
            seg = ch[start:end]
            if len(seg) >= target_ms[0]:  # >= 3s
                fname = f"utt_{idx:04d}.wav"
                path = Path(out_dir)/fname
                seg.set_channels(1).set_frame_rate(16000).export(path, format="wav")
                utter_paths.append(path)
                idx += 1
            start += target_ms[1]
    return utter_paths

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_wav", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    files = segment(args.in_wav, args.out_dir)
    print(f"wrote {len(files)} segments to {args.out_dir}")
