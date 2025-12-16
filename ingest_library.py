# File: ingest_library.py

import os
import json
import asyncio
import logging
from datetime import datetime
from typing import Dict, Any

# --- IMPORTS ---
from src.cobrapy.models.environment import CobraEnvironment
from src.cobrapy.document_processor import DocumentProcessor
from src.cobrapy.cobra_utils import (
    encode_image_base64, 
    call_llm_with_reasoning, 
    generate_transcript, 
    format_transcript_with_speakers, 
    identify_language
)
from src.cobrapy.analysis.creative_talent_scribe import CreativeTalentScribe
from run_talent_scout import run_ad_talent_scout_async

# NEW IMPORTS FOR AUDIO
from src.cobrapy.analysis.audio_analyzer import AudioAnalyzer

# --- CONFIGURATION ---
LIBRARY_ROOT = "./POC_Director_Library"
MASTER_INDEX_FILE = "master_search_index.json"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
DOC_EXTENSIONS = {".pdf", ".docx", ".txt"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("ingestion_log.txt"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

env = CobraEnvironment()
doc_processor = DocumentProcessor(env)

# --- HELPER: AUDIO PROCESSOR (UPDATED) ---
async def process_audio_asset(file_path: str, director_name: str) -> Dict:
    """
    1. Analyze Technical Audio Features (Librosa/CLAP)
    2. Transcribe Audio
    3. Send to LLM with enriched context
    """
    logger.info(f"Processing AUDIO: {file_path}")
    
    # 1. Advanced Audio Analysis (Rhythm, Mood, etc.)
    analyzer_tool = AudioAnalyzer(use_clap=True)
    audio_results = analyzer_tool.analyze_audio(file_path)
    
    audio_context = ""
    if audio_results:
        tags = ", ".join([t['tag'] for t in audio_results.semantic_tags[:3]])
        audio_context = (
            f"AUDIO CHARACTERISTICS (Objective):\n"
            f"- BPM: {audio_results.tempo:.0f}\n"
            f"- Music Driven: {audio_results.is_music_driven}\n"
            f"- FX/Atmosphere: {audio_results.is_fx_driven}\n"
            f"- Bass Intensity: {audio_results.bass_ratio:.2f}\n"
            f"- AI Predicted Moods: {tags}\n"
        )

    # 2. Transcription
    try:
        locale = identify_language(file_path, env)
        raw_transcript = generate_transcript(file_path, env, locale)
        formatted = format_transcript_with_speakers(raw_transcript)
        full_text = " ".join([f"{seg['text']}" for seg in formatted])
        
        if not full_text.strip():
            full_text = "[No speech detected]"
            
        # 3. LLM Analysis
        config = CreativeTalentScribe()
        
        # Inject our new objective data into the prompt
        system_prompt = config.system_prompt + f"\n\nCONTEXT UPDATE:\n{audio_context}"
        
        user_prompt = f"Audio Transcript:\n{full_text}"
        
        response_str = call_llm_with_reasoning(
            deployment=env.vision.deployment,
            system_message=system_prompt,
            user_prompt=user_prompt
        )
        
        # Clean response
        clean_json = response_str.strip()
        if "```json" in clean_json:
            clean_json = clean_json.split("```json")[1].split("```")[0].strip()
        elif "```" in clean_json:
            clean_json = clean_json.split("```")[1].split("```")[0].strip()
            
        analysis_data = json.loads(clean_json)

        return {
            "director_name": director_name,
            "asset_type": "audio",
            "file_path": file_path,
            "transcript_preview": full_text[:200],
            "tags": analysis_data,
            "audio_features": audio_results.to_dict() if audio_results else {}
        }

    except Exception as e:
        logger.error(f"Audio process failed for {file_path}: {e}")
        return None

# --- HELPER: IMAGE PROCESSOR ---
async def process_image_asset(file_path: str, director_name: str) -> Dict:
    # (No changes needed here, relies on standard Vision)
    logger.info(f"Processing IMAGE: {file_path}")
    try:
        base64_img = encode_image_base64(file_path)
        config = CreativeTalentScribe()
        system_prompt = config.system_prompt.replace("video segment", "still image")
        
        user_content = [
            {"type": "text", "text": "Analyze this still image from a director's portfolio."},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{base64_img}",
                    "detail": "high"
                }
            }
        ]
        
        response_str = call_llm_with_reasoning(
            deployment=env.vision.deployment,
            system_message=system_prompt,
            user_prompt=user_content
        )
        
        clean_json = response_str.strip()
        if "```json" in clean_json:
            clean_json = clean_json.split("```json")[1].split("```")[0].strip()
        elif "```" in clean_json:
            clean_json = clean_json.split("```")[1].split("```")[0].strip()

        analysis_data = json.loads(clean_json)

        return {
            "director_name": director_name,
            "asset_type": "image",
            "file_path": file_path,
            "tags": analysis_data
        }
    except Exception as e:
        logger.error(f"Image process failed for {file_path}: {e}")
        return None

# --- MAIN PROCESSOR ---
async def process_file(file_path: str, director_name: str) -> Dict:
    ext = os.path.splitext(file_path)[1].lower()
    result_file_path = f"{file_path}_analysis.json"
    
    # Checkpoint
    if os.path.exists(result_file_path):
        logger.info(f"Skipping {os.path.basename(file_path)} (Analysis found)")
        try:
            with open(result_file_path, 'r') as f:
                data = json.load(f)
                return data.get("search_document", data)
        except:
            logger.warning("Corrupt JSON, reprocessing.")

    search_doc = None

    # 1. VIDEO
    if ext in VIDEO_EXTENSIONS:
        logger.info(f"Processing VIDEO: {file_path}")
        try:
            # Runs the updated orchestrator which includes AudioAnalyzer + VisionUtils
            output = await run_ad_talent_scout_async(file_path)
            
            search_doc = {
                "director_name": director_name,
                "asset_type": "video",
                "file_path": file_path,
                "tags": output["overall_tags"], 
                "summary": output.get("overall_tags", {}).get("reasoning", "")
            }
            with open(result_file_path, "w", encoding="utf-8") as f:
                json.dump({"search_document": search_doc, "full_analysis": output}, f, indent=2)
                
        except Exception as e:
            logger.error(f"Video process failed: {e}")

    # 2. DOCUMENT
    elif ext in DOC_EXTENSIONS:
        analysis = await doc_processor.analyze_document_async(file_path)
        if analysis and "error" not in analysis:
            # Flatten keys for search index
            industries = analysis.get("specialties", [])
            artistic = analysis.get("artistic_qualities", [])
            technical = analysis.get("technical_qualities", [])
            brands = analysis.get("brands_worked_with", [])
            
            asset_doc = {
                "search_document": {
                    "director_name": director_name,
                    "asset_type": "document",
                    "file_path": file_path,
                    "tags": {
                        "artistic_qualities": artistic,
                        "technical_qualities": technical,
                        "industry_experience": industries,
                        "keywords": industries + artistic + technical + brands
                    },
                    "summary": analysis.get("summary", "")
                },
                "raw_analysis": analysis
            }
            with open(result_file_path, "w", encoding="utf-8") as f:
                json.dump(asset_doc, f, indent=2)
            search_doc = asset_doc["search_document"]

    # 3. IMAGE
    elif ext in IMAGE_EXTENSIONS:
        analysis = await process_image_asset(file_path, director_name)
        if analysis:
            search_doc = analysis
            search_doc["search_document"] = True
            with open(result_file_path, "w", encoding="utf-8") as f:
                json.dump({"search_document": search_doc}, f, indent=2)

    # 4. AUDIO
    elif ext in AUDIO_EXTENSIONS:
        analysis = await process_audio_asset(file_path, director_name)
        if analysis:
            search_doc = analysis
            search_doc["search_document"] = True
            with open(result_file_path, "w", encoding="utf-8") as f:
                json.dump({"search_document": search_doc}, f, indent=2)

    return search_doc

async def main():
    logger.info("--- STARTING LIBRARY INGESTION ---")
    if not os.path.exists(LIBRARY_ROOT):
        logger.error(f"Directory '{LIBRARY_ROOT}' not found.")
        return

    all_assets_index = []
    
    # Iterate Directors
    director_dirs = [d for d in os.listdir(LIBRARY_ROOT) if os.path.isdir(os.path.join(LIBRARY_ROOT, d))]
    
    for director_name in director_dirs:
        director_path = os.path.join(LIBRARY_ROOT, director_name)
        logger.info(f"--- Director: {director_name} ---")
        
        for root, _, files in os.walk(director_path):
            for file in files:
                file_path = os.path.join(root, file)
                if file.endswith("_analysis.json") or file.startswith("."):
                    continue
                
                asset_doc = await process_file(file_path, director_name)
                
                if asset_doc:
                    # Flatten for master index
                    tags = asset_doc.get("tags", {})
                    flat_entry = {
                        "id": str(os.path.basename(file_path)),
                        "director": asset_doc.get("director_name"),
                        "type": asset_doc.get("asset_type"),
                        "last_updated": datetime.utcnow().isoformat(),
                        "path": asset_doc.get("file_path"),
                        "tags": tags,
                        "industries": tags.get("industry_experience", []),
                        "styles": tags.get("artistic_qualities", []),
                        "techs": tags.get("technical_qualities", [])
                    }
                    all_assets_index.append(flat_entry)

    # Compile Master Index
    index_wrapper = {
        "generated_at": datetime.utcnow().isoformat(),
        "total_assets": len(all_assets_index),
        "assets": all_assets_index
    }

    with open(MASTER_INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(index_wrapper, f, indent=2)

    logger.info(f"--- INGESTION COMPLETE ---")
    logger.info(f"Master Index: {MASTER_INDEX_FILE} ({len(all_assets_index)} items)")

if __name__ == "__main__":
    asyncio.run(main())