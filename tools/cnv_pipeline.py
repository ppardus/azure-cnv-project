# tools/cnv_pipeline.py
import os, json, time, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv
from azure.storage.blob import (
    BlobServiceClient,
    ContentSettings,
    generate_container_sas,
    ContainerSasPermissions,
)
import azure.cognitiveservices.speech as speechsdk

load_dotenv()

# --- Environment ---
SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY")
SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION")
SPEECH_ENDPOINT = os.getenv("AZURE_SPEECH_ENDPOINT")  # e.g., https://eastus.api.cognitive.microsoft.com
STG_ACCOUNT = os.getenv("AZURE_STORAGE_ACCOUNT")
STG_KEY = os.getenv("AZURE_STORAGE_KEY")
STG_CONTAINER = os.getenv("AZURE_STORAGE_CONTAINER", "cnv-datasets")
PROJECT_LOCALE = os.getenv("PROJECT_LOCALE", "en-US")

# Custom Voice (illustrative; may vary for your tenant/api-version)
API_VERSION = "2021-04-30"
PATH_DATASETS = "/customvoice/datasets"
PATH_MODELS = "/customvoice/models"
PATH_DEPLOYMENTS = "/customvoice/deployments"


# --- Helpers ---
def require_env():
    missing = []
    for k in ["AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION", "AZURE_SPEECH_ENDPOINT",
              "AZURE_STORAGE_ACCOUNT", "AZURE_STORAGE_KEY"]:
        if not os.getenv(k):
            missing.append(k)
    if missing:
        print("[ERROR] Missing environment variables:", ", ".join(missing), file=sys.stderr)
        print("        Set them in your .env (see .env.example).", file=sys.stderr)
        sys.exit(2)


def soft_warn(msg: str):
    print("[WARN]", msg)


def die(msg: str, code: int = 2):
    print("[ERROR]", msg, file=sys.stderr)
    sys.exit(code)


def bsc() -> BlobServiceClient:
    return BlobServiceClient(
        account_url=f"https://{STG_ACCOUNT}.blob.core.windows.net",
        credential=STG_KEY,
    )


def ensure_container():
    c = bsc().get_container_client(STG_CONTAINER)
    try:
        c.create_container()
        print(f"[storage] created container {STG_CONTAINER}")
    except Exception:
        print(f"[storage] container {STG_CONTAINER} exists")
    return c


def upload_dataset(dataset_dir: Path):
    c = ensure_container()
    audio_dir = dataset_dir / "audio"
    if not audio_dir.exists():
        die(f"dataset/audio not found at {audio_dir}")

    # upload audio/*
    count = 0
    for p in sorted(audio_dir.glob("*.wav")):
        c.upload_blob(
            f"audio/{p.name}",
            p.read_bytes(),
            overwrite=True,
            content_settings=ContentSettings(content_type="audio/wav"),
        )
        count += 1

    # transcript.csv
    tsv = dataset_dir / "transcript.csv"
    if not tsv.exists():
        die(f"transcript.csv not found at {tsv}")
    c.upload_blob(
        "transcript.csv",
        tsv.read_bytes(),
        overwrite=True,
        content_settings=ContentSettings(content_type="text/csv"),
    )

    # consent.wav (optional)
    consent = dataset_dir / "consent.wav"
    if consent.exists():
        c.upload_blob(
            "consent.wav",
            consent.read_bytes(),
            overwrite=True,
            content_settings=ContentSettings(content_type="audio/wav"),
        )

    print(f"[upload] dataset uploaded ({count} audio files)")


def container_sas(hours=48) -> str:
    expiry = datetime.now(timezone.utc) + timedelta(hours=hours)
    sas = generate_container_sas(
        account_name=STG_ACCOUNT,
        container_name=STG_CONTAINER,
        account_key=STG_KEY,
        permission=ContainerSasPermissions(read=True, list=True),
        expiry=expiry,
    )
    return f"https://{STG_ACCOUNT}.blob.core.windows.net/{STG_CONTAINER}?{sas}"


def cv_headers():
    return {"Ocp-Apim-Subscription-Key": SPEECH_KEY, "Content-Type": "application/json"}


# --- CNV REST (gated; return None on failure so we can continue via Studio) ---
def create_dataset(dataset_name: str, locale: str):
    url = f"{SPEECH_ENDPOINT.rstrip('/')}/speechtotext/v3.0/datasets"
    payload = {
        "kind": "Acoustic",
        "contentUrl": "https://contoso.com/location",
        "displayName": dataset_name,
        "description": f"script created {datetime.now(timezone.utc).isoformat()}",
        "locale": locale,
        "containerUrl": container_sas(),
        "dataImportKind": "AzureBlobContainerWithTranscripts",
        "transcriptFile": "transcript.csv",
        "audioFolder": "audio",
    }
    r = requests.post(url, headers=cv_headers(), data=json.dumps(payload))
    print(r.json())
    if r.status_code >= 400:
        soft_warn(f"dataset API returned {r.status_code}: {r.text}")
        soft_warn("CNV REST likely not enabled for your tenant/region. Use Speech Studio to add the dataset.")
        return None
    dsid = r.json().get("id")
    print(f"[cnv] dataset id: {dsid}")
    return dsid


def train_model(dataset_id: str, model_name: str, description: str):
    if not dataset_id:
        return None
    url = f"{SPEECH_ENDPOINT.rstrip('/')}{PATH_MODELS}?api-version={API_VERSION}"
    payload = {
        "displayName": model_name,
        "description": description,
        "trainingKind": "Neural",
        "datasets": [{"id": dataset_id}],
    }
    r = requests.post(url, headers=cv_headers(), data=json.dumps(payload))
    if r.status_code >= 400:
        soft_warn(f"model API returned {r.status_code}: {r.text}")
        soft_warn("Training via REST not available. Train in Speech Studio (Custom voice → Train model).")
        return None
    mid = r.json().get("id")
    print(f"[cnv] training model id: {mid}")
    return mid


def poll_model(model_id: str, seconds=60):
    if not model_id:
        return
    url = f"{SPEECH_ENDPOINT.rstrip('/')}{PATH_MODELS}/{model_id}?api-version={API_VERSION}"
    while True:
        r = requests.get(url, headers=cv_headers())
        if r.status_code >= 400:
            soft_warn(f"poll model failed: {r.text}")
            soft_warn("Check model status in Speech Studio.")
            return
        st = (r.json().get("status") or r.json().get("trainingStatus") or "").lower()
        print(f"[cnv] model status: {st}")
        if st in ["succeeded", "ready", "completed"]:
            return
        if st in ["failed", "canceled"]:
            die("Model training failed")
        time.sleep(seconds)


def deploy_model(model_id: str, deployment_name: str):
    if not model_id:
        return None, None
    url = f"{SPEECH_ENDPOINT.rstrip('/')}{PATH_DEPLOYMENTS}?api-version={API_VERSION}"
    payload = {"displayName": deployment_name, "model": {"id": model_id}}
    r = requests.post(url, headers=cv_headers(), data=json.dumps(payload))
    if r.status_code >= 400:
        soft_warn(f"deploy API returned {r.status_code}: {r.text}")
        soft_warn("Deploy in Speech Studio (Custom voice → Deployments).")
        return None, None
    dep = r.json()
    print(f"[cnv] deployment id: {dep.get('id')}, voiceName: {dep.get('voiceName')}")
    return dep.get("id"), dep.get("voiceName")


# --- Synthesis ---
def synth(voice_name: str, text: str, out_path: str):
    if not voice_name:
        die("No voice_name provided. Paste the deployed voice name from Speech Studio and try again.")
    if not SPEECH_KEY or not SPEECH_REGION:
        die("Missing AZURE_SPEECH_KEY/AZURE_SPEECH_REGION.")

    speech_config = speechsdk.SpeechConfig(subscription=SPEECH_KEY, region=SPEECH_REGION)
    speech_config.speech_synthesis_voice_name = voice_name
    # 48kHz 192kbps MP3
    speech_config.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Audio48Khz192KBitRateMonoMp3
    )
    audio_config = speechsdk.audio.AudioOutputConfig(filename=out_path)
    result = speechsdk.SpeechSynthesizer(speech_config, audio_config).speak_text_async(text).get()
    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        print(f"[synth] wrote {out_path}")
    else:
        die(f"synthesis failed: {result.reason}")


# --- CLI ---
if __name__ == "__main__":
    import argparse

    require_env()

    ap = argparse.ArgumentParser("CNV pipeline")
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--dataset-name", default=os.getenv("DATASET_NAME", "myvoiceds"))
    ap.add_argument("--model-name", default=os.getenv("MODEL_NAME", "myvoicev1"))
    ap.add_argument("--deployment-name", default=os.getenv("DEPLOYMENT_NAME", "myvoicev1deploy"))
    ap.add_argument("--voice-name", default=os.getenv("VOICE_NAME", "myorgcnvmyvoice"))
    ap.add_argument("--text", default="This is a test of my custom neural voice.")
    ap.add_argument("--out", default="out.mp3")
    args = ap.parse_args()

    dataset_path = Path(args.dataset_dir)
    if not dataset_path.exists():
        die(f"--dataset-dir not found: {dataset_path}")

    # 1) Upload to Blob
    upload_dataset(dataset_path)

    # 2) Try programmatic dataset/model/deploy; if blocked, guide to Studio
    dsid = create_dataset(args.dataset_name, PROJECT_LOCALE)
    if dsid is None:
        print("\n>> Do this in Speech Studio: Custom voice → Datasets → +Add (upload your dataset), then Train, then Deploy.\n")

    mid = train_model(dsid, args.model_name, "auto-trained via script") if dsid else None
    if mid is None:
        print(">> After your training completes in Speech Studio, proceed to Deploy there.\n")
    else:
        poll_model(mid)

    dep_id, vname = deploy_model(mid, args.deployment_name) if mid else (None, None)

    # 3) Get voice name (from deploy response or prompt user to paste)
    use_voice = vname or args.voice_name
    if not use_voice:
        print("\n[info] Paste your deployed Voice name from Speech Studio (e.g., myorg-cnv-matthew):")
        use_voice = input("> ").strip()

    # 4) Synthesize
    synth(use_voice, args.text, args.out)
