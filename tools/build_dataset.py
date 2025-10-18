import argparse, shutil
from pathlib import Path

def build(segments_dir, transcript_csv, consent_wav, out_dir):
    out = Path(out_dir)
    (out/"audio").mkdir(parents=True, exist_ok=True)
    # copy wavs
    for p in Path(segments_dir).glob("*.wav"):
        shutil.copy(p, out/"audio"/p.name)
    # copy transcript + consent
    shutil.copy(transcript_csv, out/"transcript.csv")
    if consent_wav:
        shutil.copy(consent_wav, out/"consent.wav")
    print(f"Dataset ready at {out}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments-dir", required=True)
    ap.add_argument("--transcript", required=True)
    ap.add_argument("--consent", default=None)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    build(args.segments_dir, args.transcript, args.consent, args.out_dir)
