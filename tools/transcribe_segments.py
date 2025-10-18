import argparse, csv, os
from pathlib import Path
from dotenv import load_dotenv
import azure.cognitiveservices.speech as speechsdk

load_dotenv()

def transcribe_file(speech_config, wav_path):
    audio_config = speechsdk.audio.AudioConfig(filename=str(wav_path))
    recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)
    result = recognizer.recognize_once()
    if result.reason == speechsdk.ResultReason.RecognizedSpeech:
        return result.text
    elif result.reason == speechsdk.ResultReason.NoMatch:
        return ""
    else:
        raise RuntimeError(f"STT failed: {result.reason}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments-dir", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--locale", default=os.getenv("PROJECT_LOCALE","en-US"))
    args = ap.parse_args()

    speech_config = speechsdk.SpeechConfig(subscription=os.getenv("AZURE_SPEECH_KEY"),
                                           region=os.getenv("AZURE_SPEECH_REGION"))
    speech_config.speech_recognition_language = args.locale

    segdir = Path(args.segments_dir)
    wavs = sorted(segdir.glob("*.wav"))
    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utterance_id","text"])
        for wfile in wavs:
            text = transcribe_file(speech_config, wfile).strip()
            uid = wfile.stem
            w.writerow([uid, text])
            print(f"{uid}: {text}")

if __name__ == "__main__":
    main()
