import sounddevice as sd, soundfile as sf, sys, time, textwrap, os
CONSENT_TEXT = textwrap.dedent("""
Hello, my name is <FULL NAME>. I consent to Microsoft Azure AI Speech using my voice samples
to create a synthetic voice, and I authorize <YOUR COMPANY/NAME> to use this synthetic voice
for the approved purposes. Today’s date is <DATE>.
""").strip()

def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "consent.wav"
    print("\nRead this clearly, then press Enter to start recording:\n")
    print(CONSENT_TEXT, "\n")
    input("Press Enter to record 8 seconds...")
    sr, seconds = 16000, 8
    print("Recording...")
    data = sd.rec(int(seconds*sr), samplerate=sr, channels=1, dtype='float32')
    sd.wait()
    sf.write(out, data, sr)
    print(f"Saved {out}")

if __name__ == "__main__":
    main()
