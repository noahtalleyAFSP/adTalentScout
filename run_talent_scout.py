import os
import asyncio
from src.cobrapy.models.environment import CobraEnvironment
from src.cobrapy.video_preprocessor import VideoPreProcessor
from src.cobrapy.video_analyzer import VideoAnalyzer
from src.cobrapy.analysis.creative_talent_scribe import CreativeTalentScribe

# NEW IMPORTS
from src.cobrapy.analysis.audio_analyzer import AudioAnalyzer
from src.cobrapy.analysis.vision_utils import VisionAnalyzer

def aggregate_tags(segment_results):
    # Collect all tags from segments
    artistic = set()
    technical = set()
    industry = set()
    for seg in segment_results:
        artistic.update(seg.get('artistic_qualities', []))
        technical.update(seg.get('technical_qualities', []))
        industry.update(seg.get('industry_experience', []))
    return {
        'artistic_qualities': sorted(list(artistic)),
        'technical_qualities': sorted(list(technical)),
        'industry_experience': sorted(list(industry)),
    }

async def run_ad_talent_scout_async(video_path: str):
    env = CobraEnvironment()
    
    # 1. Pre-processing (Now with Scene Detection)
    from src.cobrapy.models.video import VideoManifest, SourceVideoMetadata, TargetPreprocessingParameters, SegmentMetadata, SourceAudioMetadata
    
    # Minimal manual manifest construction
    manifest = VideoManifest(
        name=os.path.basename(video_path),
        source_video=SourceVideoMetadata(path=video_path),
        processing_params=TargetPreprocessingParameters(
            output_directory="./output_talent_scout"
        ),
        segment_metadata=SegmentMetadata(),
        source_audio=SourceAudioMetadata(),
        segments=[]
    )
    
    processor = VideoPreProcessor(manifest, env)
    manifest_path = processor.preprocess_video(segment_length=10, fps=1.0) # FPS lowered because we dedupe
    
    # 2. Objective Analysis (The "Senses")
    print("--- 2a. Running Objective Audio/Visual Analysis ---")
    
    # Initialize Analyzers
    audio_tool = AudioAnalyzer(use_clap=True)
    
    # Analyze Global Audio (Full Track)
    # Note: You might need to locate the extracted wav file from preprocessor output
    audio_path = processor.manifest.source_audio.path
    audio_data = None
    if audio_path and os.path.exists(audio_path):
        audio_data = audio_tool.analyze_audio(audio_path)
    
    # 3. LLM Analysis (The "Brain")
    print("--- 2b. Starting Creative Talent Analysis (LLM) ---")
    analyzer = VideoAnalyzer(manifest_path, env)
    config = CreativeTalentScribe()
    
    # INJECT OBJECTIVE DATA INTO LLM CONTEXT
    # We do this by modifying the config's system prompt dynamically or 
    # relying on the Analyzer to inject it if we pass it.
    # For simplicity, let's inject Global Audio Data into the Config class context
    
    if audio_data:
        audio_context = f"""
        OBJECTIVE AUDIO DATA:
        - BPM: {audio_data.tempo}
        - Beat Strength: {audio_data.beat_strength:.2f} (High > 1.5)
        - Dialogue Dominant: {audio_data.is_dialogue_driven}
        - Music Dominant: {audio_data.is_music_driven}
        - CLAP Tags: {[t['tag'] for t in audio_data.semantic_tags]}
        """
        # Append to system prompt
        config.system_prompt += f"\n\n{audio_context}"

    # Vision Analysis per segment happens inside the loop or pre-calculated
    # Here we update the loop logic. 
    # Since VideoAnalyzer handles the loop, we might need to subclass it or 
    # run vision analysis here and save it to segment metadata.
    
    for seg in processor.manifest.segments:
        # Run Vision Utils
        frames = seg.segment_frames_file_path
        
        # 1. Deduplicate
        unique_frames = VisionAnalyzer.deduplicate_frames(frames)
        seg.segment_frames_file_path = unique_frames # Update manifest to use fewer frames
        
        # 2. Motion Analysis
        motion_data = VisionAnalyzer.analyze_camera_motion(unique_frames)
        
        # 3. Slow Mo
        is_slow_mo = VisionAnalyzer.detect_slow_motion(video_path, seg.start_time, seg.end_time)
        
        # Save this to the segment so the LLM Prompt Generator can read it
        # (You'll need to add a 'metadata' dict field to your Segment model in video.py)
        if not hasattr(seg, 'metadata'): seg.metadata = {}
        seg.metadata['vision_data'] = {
            "motion_style": motion_data['style'],
            "is_slow_motion": is_slow_mo
        }

    # Run standard LLM analysis
    # Ensure VideoAnalyzer._generate_segment_prompt reads 'seg.metadata' and adds it to User Prompt
    segment_results = await analyzer._analyze_segment_list_async(config)
    
    # Aggregate tags
    overall_tags = aggregate_tags(segment_results)
    
    # Optionally, run a final LLM call for reasoning/summary
    if getattr(config, 'run_final_summary', False):
        messages = [
            {"role": "system", "content": config.summary_prompt},
            {"role": "user", "content": str(segment_results)}
        ]
        
        # --- THE FIX: Convert Object to String ---
        response_obj = analyzer._call_llm(messages)
        # We enforce string conversion here so JSON doesn't crash
        overall_tags['reasoning'] = str(response_obj) 
        # -----------------------------------------

    # Structure output
    output = {
        "segments": segment_results,
        "overall_tags": overall_tags
    }
    print("--- 3. Analysis Complete ---")
    print(f"Final Aggregated Output: {output['overall_tags']}")
    
    return output

if __name__ == "__main__":
    # Replace with your actual video file for testing
    VIDEO_FILE = r"C:\Users\Admin\Desktop\support partners\Q4\19th_and_park\adTalentScout\POC_Director_Library\dir_03_mayaSantos\mayaSantosVid_2.mp4"
    if os.path.exists(VIDEO_FILE):
        asyncio.run(run_ad_talent_scout_async(VIDEO_FILE))
    else:
        print("Please update VIDEO_FILE path to run this script directly.")