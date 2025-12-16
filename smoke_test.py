import os
import sys
import asyncio
import logging
import shutil
import cv2
import numpy as np

# Configure logging to see what's happening
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- CONFIGURATION ---
# Path to a real video file to test with. 
# It should be short (e.g. 10-30 seconds) to make the test fast.
TEST_VIDEO_PATH = r"C:\Users\Admin\Desktop\support partners\Q4\19th_and_park\adTalentScout\POC_Director_Library\dir_03_mayaSantos\mayaSantosVid_1.mp4" 
OUTPUT_DIR = "./smoke_test_output"

# Ensure clean state
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- IMPORTS TO TEST ---
logger.info("1. Testing Imports...")
try:
    from src.cobrapy.analysis.audio_analyzer import AudioAnalyzer
    from src.cobrapy.analysis.vision_utils import VisionAnalyzer
    from src.cobrapy.video_preprocessor import VideoPreProcessor
    from src.cobrapy.models.environment import CobraEnvironment
    from src.cobrapy.models.video import VideoManifest, SourceVideoMetadata, TargetPreprocessingParameters
    from run_talent_scout import run_ad_talent_scout_async
    from src.cobrapy.cobra_utils import extract_base_audio
    logger.info("✅ Imports successful.")
except ImportError as e:
    logger.error(f"❌ Import failed: {e}")
    sys.exit(1)

async def test_audio_analysis(video_path):
    logger.info("--- Testing Audio Analyzer ---")
    
    audio_path = os.path.join(OUTPUT_DIR, "test_audio.wav")
    try:
        extract_base_audio(video_path, audio_path)
    except Exception as e:
        logger.warning(f"Could not extract audio: {e}")
        return

    # Enable CLAP if you want to test the new "Horror" prompts
    # But for raw granularity check, CLAP=False is fine
    analyzer = AudioAnalyzer(use_clap=False) 
    try:
        result = analyzer.analyze_audio(audio_path)
        if result:
            logger.info(f"✅ Audio Analysis Success:")
            logger.info(f"   - Tempo: {result.tempo:.1f}")
            logger.info(f"   - Beat Strength: {result.beat_strength:.2f}")
            logger.info(f"   - Bass Ratio: {result.bass_ratio:.2f} (Look for > 0.3 for Ominous Bass)")
            logger.info(f"   - Treble Ratio: {result.treble_ratio:.2f} (Look for > 0.25 for Harsh Spikes)")
            logger.info(f"   - Dynamic Int.: {result.dynamic_intensity:.2f} (Look for > 0.5 for Spikes)")
            logger.info(f"   - CLASSIFICATION RESULTS:")
            logger.info(f"     * Music Driven: {result.is_music_driven}")
            logger.info(f"     * FX/Atmosphere: {result.is_fx_driven}")
            logger.info(f"     * Dialogue: {result.is_dialogue_driven}")
        else:
            logger.error("❌ Audio Analysis returned None.")
    except Exception as e:
        logger.error(f"❌ Audio Analysis Exception: {e}", exc_info=True)

async def test_vision_analysis(video_path):
    logger.info("--- Testing Vision Analyzer ---")
    
    # 1. Extract 5 frames using OpenCV
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_paths = []
    count = 0
    while count < 5 and cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        # Save frame to disk (VisionAnalyzer reads from disk)
        fpath = os.path.join(OUTPUT_DIR, f"frame_{count}.jpg")
        cv2.imwrite(fpath, frame)
        frame_paths.append(fpath)
        count += 1
    cap.release()
    
    if len(frame_paths) < 2:
        logger.warning("Not enough frames extracted for vision test.")
        return

    # 2. Test Optical Flow
    try:
        motion = VisionAnalyzer.analyze_camera_motion(frame_paths)
        logger.info(f"✅ Camera Motion Test: {motion}")
    except Exception as e:
        logger.error(f"❌ Camera Motion Failed: {e}")

    # 3. Test Deduplication
    try:
        unique = VisionAnalyzer.deduplicate_frames(frame_paths)
        logger.info(f"✅ Deduplication Test: Sent {len(frame_paths)}, Kept {len(unique)}")
    except Exception as e:
        logger.error(f"❌ Deduplication Failed: {e}")

async def test_end_to_end_pipeline(video_path):
    logger.info("--- Testing Full Pipeline (Integration) ---")
    logger.info("This will run the actual preprocessor and LLM calls. Press Ctrl+C to abort if needed.")
    
    try:
        # Use a small segment length to force functionality without massive processing
        result = await run_ad_talent_scout_async(video_path)
        
        if result and "overall_tags" in result:
            logger.info("✅ Pipeline Integration Success!")
            logger.info(f"   - Tags Generated: {result['overall_tags']}")
        else:
            logger.error("❌ Pipeline finished but returned invalid result.")
            
    except Exception as e:
        logger.error(f"❌ Pipeline Integration Failed: {e}")

async def main():
    if not os.path.exists(TEST_VIDEO_PATH):
        logger.error(f"❌ Test video not found at: {TEST_VIDEO_PATH}")
        logger.error("Please place a valid .mp4 file there to run the test.")
        return

    logger.info(f"Target Video: {TEST_VIDEO_PATH}")

    # Run Unit Tests
    await test_audio_analysis(TEST_VIDEO_PATH)
    await test_vision_analysis(TEST_VIDEO_PATH)
    
    # Run Integration Test
    # Uncomment the line below to run the FULL pipeline (requires Azure keys to be set)
    # await test_end_to_end_pipeline(TEST_VIDEO_PATH)
    
    logger.info("🏁 Smoke Test Complete.")

if __name__ == "__main__":
    asyncio.run(main())