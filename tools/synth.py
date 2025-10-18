import os, argparse
from dotenv import load_dotenv
import azure.cognitiveservices.speech as speechsdk
load_dotenv()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice-name", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = speechsdk.SpeechConfig(subscription=os.getenv("AZURE_SPEECH_KEY"),
                                 region=os.getenv("AZURE_SPEECH_REGION"))
    cfg.speech_synthesis_voice_name = args.voice_name
    cfg.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Audio48Khz192KBitRateMonoMp3
    )
    audio = speechsdk.audio.AudioOutputConfig(filename=args.out)
    res = speechsdk.SpeechSynthesizer(cfg, audio).speak_text_async(args.text).get()
    assert res.reason == speechsdk.ResultReason.SynthesizingAudioCompleted, res.reason
    print(f"Saved {args.out}")

if __name__ == "__main__":
    main()
