import os
import json
import uuid
import time
import requests
import logging
from typing import Union, Optional, Dict, Any
from collections import Counter
from datetime import datetime, timedelta
from shutil import rmtree
import subprocess
import concurrent.futures

from openai import OpenAI
import openai
from dotenv import load_dotenv
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log
)

from azure.storage.blob import BlobServiceClient, generate_blob_sas, BlobSasPermissions
import azure.cognitiveservices.speech as speechsdk

# Import models
from .models.video import VideoManifest
from .models.environment import CobraEnvironment

try:
    from .analysis.languageIdentification import identify_languages_from_video, LIDResult
except ImportError:
    print("[WARN] Could not import languageIdentification module. Language ID may not work properly.")
    identify_languages_from_video = None

# Load environment variables
load_dotenv()

# Setup logger
retry_logger = logging.getLogger("tenacity_retry")

def encode_image_base64(image_path):
    import base64

    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def generate_safe_dir_name(name: str) -> str:
    import re

    # Replace unsafe characters with underscores
    return re.sub(r'[<>:"/\\|?*.]', "_", name).replace(" ", "_")


# --- UPDATED: Using comprehensive language identification system ---
def identify_language(audio_file_path: str, env: CobraEnvironment) -> str:
    """
    Identifies the predominant language from an audio file using
    the comprehensive language identification system that chunks audio
    and analyzes multiple segments for better accuracy.
    """
    if identify_languages_from_video is None:
        print("[WARN] Comprehensive language identification not available, falling back to simple detection.")
        return _identify_language_fallback(audio_file_path, env)

    print(f"Running comprehensive language identification on: {audio_file_path}")

    try:
        # Use the comprehensive language identification system
        lid_result = identify_languages_from_video(
            video_mp4=audio_file_path,  # Works with audio files too
            max_sample_seconds=90,      # Sample up to 1.5 minutes (faster)
            chunk_seconds=15,           # 15-second chunks (faster processing)
            seed=42,                    # Consistent results
            verify_arabic="auto",       # Auto-detect Arabic variants
            probe_count=3,              # Even fewer probes for speed
            probe_seconds=8,            # Shorter probes
            text_dialect_asr="azure",   # Use Azure for dialect verification
            vad="on",                   # Voice activity detection
            target_sampled_seconds=75,  # Sample 75 seconds total (faster)
            stagea_window_seconds=12,   # 12-second windows (faster)
            azure_timeout_seconds=45,   # 45-second timeout (faster)
        )

        # Extract the primary language code
        if lid_result and lid_result.detected_languages:
            primary_locale = lid_result.detected_languages[0]  # Most detected language
            print(f"Comprehensive LID detected primary language: {primary_locale}")

            # If it's Arabic, we might want to use a more specific variant
            if primary_locale.startswith("ar-"):
                # Use the variant detection if available
                if hasattr(lid_result, 'arabic_variant') and lid_result.arabic_variant:
                    return lid_result.arabic_variant
                else:
                    return primary_locale  # Fall back to the detected locale

            return primary_locale
        else:
            print("[WARN] No languages detected, defaulting to ar-EG")
            return "ar-EG"

    except Exception as e:
        print(f"[ERROR] Comprehensive language identification failed: {e}")
        print("[WARN] Falling back to simple detection.")
        return _identify_language_fallback(audio_file_path, env)

def _identify_language_fallback(audio_file_path: str, env: CobraEnvironment) -> str:
    """
    Fallback language identification using simple Azure SDK approach.
    """
    if env.batch_speech is None:
        raise ValueError("AzureBatchSpeechConfig (AZURE_SPEECH_KEY/REGION) is not set.")

    speech_config = speechsdk.SpeechConfig(
        subscription=env.batch_speech.speech_key.get_secret_value(),
        region=env.batch_speech.speech_region
    )

    # Expanded list of languages
    candidate_languages = [
        'en-US', 'fr-FR', 'ar-EG', 'ar-SA', 'ar-AE', 'ar-KW', 'ar-QA'
    ]

    auto_detect_config = speechsdk.AutoDetectSourceLanguageConfig(languages=candidate_languages)
    audio_config = speechsdk.audio.AudioConfig(filename=audio_file_path)

    recognizer = speechsdk.SourceLanguageRecognizer(
        speech_config=speech_config,
        auto_detect_source_language_config=auto_detect_config,
        audio_config=audio_config
    )

    print(f"Identifying language from audio: {audio_file_path} (fallback method)...")

    # Use recognize_once for simplicity
    result = recognizer.recognize_once()

    if result.reason == speechsdk.ResultReason.RecognizedSpeech:
        detected_lang = result.properties[speechsdk.PropertyId.SpeechServiceConnection_AutoDetectSourceLanguageResult]
        print(f"Language identified: {detected_lang}")
        return detected_lang

    elif result.reason == speechsdk.ResultReason.NoMatch:
        print(f"[WARN] Language not recognized from candidates: {candidate_languages}. Defaulting to 'ar-EG'.")
        return "ar-EG"

    elif result.reason == speechsdk.ResultReason.Canceled:
        cancellation_details = result.cancellation_details
        print(f"[ERROR] Language identification canceled: {cancellation_details.reason}")
        if cancellation_details.reason == speechsdk.CancellationReason.Error:
            print(f"Error details: {cancellation_details.error_details}")
        print(f"[WARN] Defaulting to 'ar-EG' due to cancellation.")
        return "ar-EG"

    print("[WARN] Unknown language ID failure. Defaulting to 'ar-EG'.")
    return "ar-EG"


# --- REPLACED FUNCTION: BATCH TRANSCRIPTION (WITH CORRECT timeToLive) ---
def generate_transcript(audio_file_path: str, env: CobraEnvironment, locale: str):
    """
    Submit a Batch Transcription job via REST and return the JSON result.
    """
    if env.batch_speech is None:
        raise ValueError("AzureBatchSpeechConfig is not set in the environment.")

    # 1) Upload to Blob
    storage_conn_str = env.batch_speech.storage_connection_string.get_secret_value()
    container_name   = env.batch_speech.storage_container_name

    blob_service_client = BlobServiceClient.from_connection_string(storage_conn_str)
    blob_name = f"audio-inputs/{os.path.basename(audio_file_path)}_{uuid.uuid4()}.wav"
    blob_client = blob_service_client.get_blob_client(container=container_name, blob=blob_name)
    with open(audio_file_path, "rb") as data:
        blob_client.upload_blob(data, overwrite=True)

    # Create a READ SAS for the audio
    sas_token = generate_blob_sas(
        account_name=blob_client.account_name,
        container_name=blob_client.container_name,
        blob_name=blob_client.blob_name,
        account_key=blob_client.credential.account_key,
        permission=BlobSasPermissions(read=True),
        expiry=datetime.utcnow() + timedelta(hours=48), 
    )
    audio_file_sas_url = f"{blob_client.url}?{sas_token}"

    # 2) Submit batch transcription job via REST
    speech_key    = env.batch_speech.speech_key.get_secret_value()
    speech_region = env.batch_speech.speech_region
    base = f"https://{speech_region}.api.cognitive.microsoft.com"
    submit_url = f"{base}/speechtotext/v3.2/transcriptions"
    headers = {
        "Ocp-Apim-Subscription-Key": speech_key,
        "Content-Type": "application/json",
    }

    body = {
        "contentUrls": [audio_file_sas_url],
        "locale": locale,
        "displayName": f"cobrapy_job_{uuid.uuid4()}",
        "properties": {
            "diarizationEnabled": True,
            "diarization": {               
                "speakers": {
                    "minCount": 1,
                    "maxCount": 10
                }
            },
            "wordLevelTimestampsEnabled": True,
            "timeToLiveHours": 24,  # Must be >= 6 hours
        },
    }

    submit_resp = requests.post(submit_url, headers=headers, json=body, timeout=30)
    submit_resp.raise_for_status()
    job = submit_resp.json()
    print(f"Submit response: {job}")  # Debug output
    
    # Extract job ID more carefully
    job_id = job.get("id")
    if not job_id:
        # Try to extract from self URL
        self_url = job.get("self", "")
        if self_url:
            job_id = self_url.split("/")[-1]
            job_id = job_id.split("?")[0]
    
    if not job_id:
        raise RuntimeError(f"Could not get transcription id from submit response: {job}")
    
    print(f"Extracted job ID: {job_id}")  # Debug output

    # 3) Poll job until completion
    status_url = f"{base}/speechtotext/v3.2/transcriptions/{job_id}"
    start_poll = time.time()
    while True:
        time.sleep(10)
        s = requests.get(status_url, headers=headers, timeout=20)
        s.raise_for_status()
        status_payload = s.json()
        status = status_payload.get("status")
        print(f"Job status: {status} (elapsed: {get_elapsed_time(start_poll)})")
        if status in ("Succeeded", "Failed"):
            if status == "Failed":
                raise RuntimeError(f"Transcription failed: {status_payload}")
            break

    # 4) List files and fetch the 'transcription' file
    files_url = f"{base}/speechtotext/v3.2/transcriptions/{job_id}/files"
    files_resp = requests.get(files_url, headers=headers, timeout=20)
    files_resp.raise_for_status()
    files = files_resp.json()

    content_url = None
    for f in (files.get("values") or []):
        if f.get("kind", "").lower() in ("transcription", "transcript"):
            links = f.get("links") or {}
            content_url = links.get("contentUrl")
            if content_url:
                break
    if not content_url:
        raise RuntimeError(f"Could not find transcription result file for job {job_id}: {files}")

    # 5) Download JSON
    result_resp = requests.get(content_url, timeout=60)
    result_resp.raise_for_status()
    result_json = result_resp.json()

    # 6) Clean up the uploaded blob
    try:
        blob_client.delete_blob()
    except Exception as e:
        print(f"[WARN] Failed to delete blob {blob_name}: {e}")

    return result_json

# --- REPLACED FUNCTION: BATCH JSON PARSER ---
def parse_transcript(
    transcripton_object: dict, start_time: float, end_time: float
):
    """
    Parses a transcript JSON from the Azure Batch API and
    extracts diarized text for a specific time segment.
    """
    if not transcripton_object:
        return None

    phrases = transcripton_object.get("recognizedPhrases") or transcripton_object.get("combinedRecognizedPhrases") or []
    if not phrases:
        return None

    segment_texts = []

    # Convert segment times to ticks for comparison
    start_ticks = start_time * 10_000_000
    end_ticks = end_time * 10_000_000

    for phrase in phrases:
        try:
            phrase_start_ticks = int(phrase.get("offsetInTicks", 0))
            phrase_duration_ticks = int(phrase.get("durationInTicks", 0))
            phrase_end_ticks = phrase_start_ticks + phrase_duration_ticks

            if (phrase_start_ticks < end_ticks) and (phrase_end_ticks > start_ticks):
                text = phrase.get("nBest", [{}])[0].get("display", "").strip()

                if text:
                    spk = phrase.get("speaker", None)
                    if not spk or spk == 0:
                        spk = phrase.get("speakerId", None)

                    if not spk or spk == 0:
                        words = phrase.get("nBest", [{}])[0].get("words", []) or []
                        ids = [w.get("speakerId") for w in words if isinstance(w, dict) and w.get("speakerId")]
                        if ids:
                            spk = Counter(ids).most_common(1)[0][0]

                    speaker_label = f"Speaker {spk}" if spk and spk != 0 else "Unknown Speaker"
                    segment_texts.append(f"{speaker_label}: {text}")
        
        except Exception as e:
            print(f"[WARN] Error parsing transcript phrase: {e}. Phrase: {phrase}")
            continue

    if not segment_texts:
        return None

    return " ".join(segment_texts)


def format_transcript_with_speakers(transcript_object: dict) -> list:
    """
    Formats Azure Batch transcription JSON into structured format with speaker info.
    """
    if not transcript_object:
        return []

    phrases = transcript_object.get("recognizedPhrases") or transcript_object.get("combinedRecognizedPhrases") or []
    if not phrases:
        return []

    formatted_segments = []

    for phrase in phrases:
        try:
            phrase_start_ticks = int(phrase.get("offsetInTicks", 0))
            phrase_duration_ticks = int(phrase.get("durationInTicks", 0))
            
            start_seconds = phrase_start_ticks / 10_000_000
            duration_seconds = phrase_duration_ticks / 10_000_000
            end_seconds = start_seconds + duration_seconds
            
            text = phrase.get("nBest", [{}])[0].get("display", "").strip()
            
            if not text:
                continue
                
            speaker = phrase.get("speaker", None)
            if not speaker or speaker == 0:
                speaker = phrase.get("speakerId", None)
                
            if not speaker or speaker == 0:
                words = phrase.get("nBest", [{}])[0].get("words", []) or []
                speaker_ids = [w.get("speakerId") for w in words if isinstance(w, dict) and w.get("speakerId")]
                if speaker_ids:
                    speaker = Counter(speaker_ids).most_common(1)[0][0]
                else:
                    speaker = 1 
            
            formatted_segments.append({
                "speaker": speaker,
                "text": text,
                "start": round(start_seconds, 2),
                "end": round(end_seconds, 2),
                "duration": round(duration_seconds, 2)
            })
            
        except Exception as e:
            print(f"[WARN] Error formatting transcript phrase: {e}. Phrase: {phrase}")
            continue

    return formatted_segments


def get_file_info(video_path):
    import json
    import wave
    import contextlib
    file_info = {}
    cmd = [
        "ffprobe",
        "-i", video_path,
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        "-hide_banner",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        ffprobe_data = json.loads(result.stdout)
        for stream in ffprobe_data.get("streams", []):
            if stream["codec_type"] == "video":
                file_info["video_info"] = stream
            if stream["codec_type"] == "audio":
                file_info["audio_info"] = stream
    except Exception as e:
        print(f"[WARN] ffprobe failed: {e}")
    if video_path.lower().endswith(".wav"):
        try:
            with contextlib.closing(wave.open(video_path, 'rb')) as wf:
                file_info["audio_info"] = {
                    "codec_type": "audio",
                    "channels": wf.getnchannels(),
                    "sample_width": wf.getsampwidth(),
                    "framerate": wf.getframerate(),
                    "nframes": wf.getnframes(),
                    "duration": wf.getnframes() / float(wf.getframerate()),
                    "bits_per_sample": wf.getsampwidth() * 8,
                }
        except Exception as e:
            print(f"[WARN] Could not read WAV file: {e}")
    return file_info


def segment_and_extract(
    start_time, end_time, input_video_path, segment_path, frames_dir, fps
):
    segment_file_name = "segment.mp4"
    segment_video_path = os.path.join(segment_path, segment_file_name)
    cmd_extract_segment = [
        "ffmpeg",
        "-ss",
        str(start_time),
        "-to",
        str(end_time),
        "-i",
        input_video_path,
        "-c",
        "copy",
        segment_video_path,
        "-hide_banner",
        "-loglevel",
        "error",
    ]
    subprocess.run(cmd_extract_segment, check=True)

    output_pattern = os.path.join(frames_dir, "frame_%05d.jpg")
    cmd_extract_frames = [
        "ffmpeg",
        "-i",
        segment_video_path,
        "-vf",
        f"fps={fps}",
        "-q:v",
        "2", 
        output_pattern,
        "-hide_banner",
        "-loglevel",
        "error",
    ]
    subprocess.run(cmd_extract_frames, check=True)


def extract_base_audio(video_path, audio_path):
    cmd = [
        "ffmpeg",
        "-i", video_path,
        "-map", "0:a:0", 
        "-acodec", "pcm_s16le", 
        "-ar", "16000", 
        "-ac", "1", 
        audio_path,
        "-y", 
        "-hide_banner",
        "-loglevel", "error",
    ]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] FFmpeg audio extraction failed: {e}")
        if "Stream map '0:a:0' matches no streams" in str(e.stderr):
            print("[INFO] No audio stream found in the video.")
            with open(audio_path, 'w') as f:
                pass
        else:
            raise 


def extract_audio_chunk(args):
    try:
        video_path, start, end, audio_chunk_path = args
        cmd = [
            "ffmpeg",
            "-i", video_path,
            "-ss", str(start),
            "-to", str(end),
            "-map", "0:a:0", 
            "-acodec", "pcm_s16le", 
            "-ar", "16000", 
            "-ac", "1", 
            audio_chunk_path,
            "-y",
            "-hide_banner",
            "-loglevel", "error",
        ]
        subprocess.run(cmd, check=True)
        return {"success": True, "path": audio_chunk_path, "start": start}
    except Exception as e:
        print(f"[ERROR] extract_audio_chunk failed for args={args}: {e}")
        return {"success": False, "error": str(e), "args": args}


def parallelize_audio(extract_args_list, max_workers):
    print(
        f"Extracting audio chunks in parallel using {max_workers} workers...")
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for res in executor.map(extract_audio_chunk, extract_args_list):
            results.append(res)
    successes = [ (r["path"], r["start"]) for r in results if r.get("success") ]
    failures = [ r for r in results if not r.get("success") ]
    if failures:
        print(f"[WARN] Some audio chunks failed to extract: {len(failures)} failures")
    return successes


class CombinedTranscription:
    def __init__(self):
        self.words = []
        self.segments = []
        self.text = ""
        self.duration = 0.0

def parallelize_transcription(process_args_list):
    print(f"Processing audio chunks in parallel using {2} workers...")
    transcripts = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as executor:
        for res in executor.map(process_chunk, process_args_list):
            transcripts.append(res)
    valid_transcripts = [t for t in transcripts if t is not None]
    if not valid_transcripts:
        print("[ERROR] No valid transcripts produced from chunks")
        return None

    if len(valid_transcripts) == 1:
        return valid_transcripts[0]

    combined = CombinedTranscription()

    for t in valid_transcripts:
        if hasattr(t, "words") and t.words:
            combined.words.extend(t.words)
        if hasattr(t, "segments") and t.segments:
            combined.segments.extend(t.segments)
        if hasattr(t, "text"):
            combined.text += t.text
        if hasattr(t, "duration"):
            combined.duration += t.duration

    return combined


def process_chunk(args):
    try:
        audio_chunk_path, start_time = args
        print(f"[WARN] process_chunk is deprecated and should not be called in Batch API flow.")
        return None 
        
    except Exception as e:
        print(f"[ERROR] process_chunk failed for {args}: {e}")
        return None


def validate_video_manifest(video_manifest: Union[str, VideoManifest]) -> VideoManifest:
    if isinstance(video_manifest, str):
        if os.path.isfile(video_manifest):
            with open(video_manifest, "r", encoding="utf-8") as f:
                video_manifest = VideoManifest.model_validate_json(
                    json_data=f.read())
            return video_manifest
        else:
            raise FileNotFoundError(
                f"video_manifest file not found in {video_manifest}"
            )
    elif isinstance(video_manifest, VideoManifest):
        return video_manifest
    else:
        raise ValueError(
            "video_manifest must be a string or a VideoManifest object")


def get_elapsed_time(start_time):
    import time

    elapsed = time.time() - start_time
    return "{:.1f}s".format(elapsed)


def write_video_manifest(manifest):
    video_manifest_path = os.path.join(
        manifest.processing_params.output_directory, f"_video_manifest.json"
    )
    with open(video_manifest_path, "w", encoding="utf-8") as f:
        f.write(manifest.model_dump_json(indent=4, exclude={"audio_transcription"}))

    print(f"Video manifest for {manifest.name} saved to {video_manifest_path}")

    manifest.video_manifest_path = video_manifest_path


def prepare_outputs_directory(
    file_name: str,
    segment_length: int,
    frames_per_second: float,
    output_directory: Optional[str] = None,
    overwrite_output=False,
    output_directory_prefix="",
):

    if output_directory is None:
        safe_dir_name = generate_safe_dir_name(file_name)
        asset_directory_name = f"{output_directory_prefix}{safe_dir_name}_{frames_per_second:.2f}fps_{segment_length}sSegs_cobra"
        asset_directory_path = os.path.join(
            ".",
            asset_directory_name,
        )
    else:
        asset_directory_path = output_directory

    if not os.path.exists(asset_directory_path):
        os.makedirs(asset_directory_path)
    else:
        if overwrite_output is True:
            rmtree(asset_directory_path)
            os.makedirs(asset_directory_path)
        else:
            raise FileExistsError(
                f"Directory already exists: {asset_directory_path}. If you would like to overwrite it, set overwrite_output=True"
            )
    return asset_directory_path


# ---------------------------------------------------------------------------
# NEW: RESPONSES API UTILITIES
# ---------------------------------------------------------------------------

def extract_text_from_response(response) -> str:
    """
    Extracts text from the Responses API object.
    """
    try:
        if not hasattr(response, 'output') or not response.output:
            print("[WARN] Response object has no 'output' list.")
            return ""

        for item in response.output:
            item_type = getattr(item, 'type', None)
            
            if item_type != 'message':
                continue
                
            if not hasattr(item, 'content') or item.content is None:
                continue
            
            for block in item.content:
                if getattr(block, "type", None) == "output_text":
                    return block.text
                if hasattr(block, "text"):
                    return block.text
        
        print("[WARN] No text block found in any output item.")
        return ""
        
    except Exception as e:
        print(f"[ERROR] Failed to extract text: {e}")
        return ""

def _convert_messages_to_responses_format(system_message: str, user_prompt: Union[str, list]) -> tuple[str, list]:
    """
    Converts standard OpenAI Chat format to Responses API format.
    CRITICAL FIX: Maps "image_url" -> "input_image" AND flattens structure.
    """
    instructions = system_message or ""
    
    if isinstance(user_prompt, str):
        input_payload = [{
            "role": "user",
            "content": [{"type": "input_text", "text": user_prompt}]
        }]
        return instructions, input_payload

    if isinstance(user_prompt, list):
        converted_content = []
        for item in user_prompt:
            if item.get("type") == "text":
                converted_content.append({"type": "input_text", "text": item["text"]})
            elif item.get("type") == "image_url":
                # --- THE FIX ---
                # 1. Change type to input_image
                # 2. FLATTEN the image_url. It must be a string, not a dict {"url": "..."}
                img_data = item.get("image_url", {})
                if isinstance(img_data, dict):
                    url_str = img_data.get("url", "")
                else:
                    url_str = str(img_data)
                
                converted_content.append({
                    "type": "input_image", 
                    "image_url": url_str
                })
            else:
                converted_content.append(item)
        
        input_payload = [{
            "role": "user",
            "content": converted_content
        }]
        return instructions, input_payload

    return instructions, []

# ---------------------------------------------------------------------------
# UPDATED LLM CALLER (Use OpenAI SDK + Responses API)
# ---------------------------------------------------------------------------

@retry(
    wait=wait_exponential(multiplier=1, min=4, max=60),
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type((
        openai.RateLimitError,
        openai.APIConnectionError, 
        openai.InternalServerError,
        openai.APIError
    )),
    before_sleep=before_sleep_log(retry_logger, logging.WARNING)
)
def call_llm_with_reasoning(
    deployment: str,
    system_message: str,
    user_prompt: Union[str, list],
    *,
    max_tokens: int = 100000,
    reasoning_effort: str = "high", 
    verbosity: str = "low",
    debug_file: str = "",
    api_key: str | None = None,
    api_version: str | None = None,
    azure_endpoint: str | None = None,
) -> str:
    """
    Uses the OpenAI Python SDK to call the Azure Responses API.
    """
    api_key = api_key or os.getenv("AZURE_OPENAI_API_KEY")
    azure_endpoint = azure_endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")

    if not api_key or not azure_endpoint:
        raise ValueError("Missing credentials for OpenAI Client.")

    client = OpenAI(
        api_key=api_key,
        base_url=f"{azure_endpoint.rstrip('/')}/openai/v1/"
    )

    instructions, input_payload = _convert_messages_to_responses_format(system_message, user_prompt)

    if debug_file:
        try:
            with open(f"{debug_file}_system.txt", "w", encoding="utf-8") as f:
                f.write(instructions)
            with open(f"{debug_file}_user.txt", "w", encoding="utf-8") as f:
                f.write(json.dumps(input_payload, indent=2))
        except Exception as e:
            print(f"Debug write failed: {e}")

    try:
        response = client.responses.create(
            model=deployment,
            instructions=instructions,
            input=input_payload,
            max_output_tokens=max_tokens,
        )
        
        result_text = extract_text_from_response(response)

        if debug_file:
            try:
                with open(f"{debug_file}_response.txt", "w", encoding="utf-8") as f:
                    f.write(result_text)
            except Exception:
                pass

        return result_text

    except Exception as e:
        print(f"[ERROR] LLM Call Failed: {e}")
        return ""