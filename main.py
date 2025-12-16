#!/usr/bin/env python3
"""
CobraPy Video Analysis System - Main Entry Point

This script demonstrates how to use the CobraPy system to analyze videos
with custom parameters: 1 fps and 30-second segments.

Usage:
    python main.py

Requirements:
    1. Set up environment variables (see .env.example)
    2. Install dependencies: pip install -e .
    3. Have FFmpeg installed on your system
"""

import sys
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables BEFORE importing cobrapy
load_dotenv()

# Add the src directory to Python path so we can import cobrapy
sys.path.insert(0, str(Path(__file__).parent / "src"))

from cobrapy import VideoClient
from cobrapy.analysis import ActionSummary, BasicSummary, SequentialActionSummary
from cobrapy.analysis.chapter_summary import ChapterAnalysis


def main():
    """
    Main function to demonstrate video analysis with custom parameters.
    """
    print("=" * 60)
    print("CobraPy Video Analysis System")
    print("=" * 60)
    
    # Step 1: Create VideoClient object
    print("\nStep 1: Creating VideoClient object...")
    
    # Replace this path with your actual video file path
    video_path = r"C:\Users\Admin\Desktop\support partners\Q4\MBC\cobrapy-main\testVideos\3000021916_7704974000.mp4"
    
    # Check if video file exists
    if not os.path.exists(video_path):
        print(f"❌ Error: Video file not found at {video_path}")
        print("Please update the 'video_path' variable in main.py with the correct path to your video file.")
        return
    
    try:
        client = VideoClient(video_path=video_path)
        print(f"[OK] VideoClient created successfully for: {client.manifest.name}")
        duration = float(client.manifest.source_video.duration) if client.manifest.source_video.duration else 0
        print(f"[INFO] Video duration: {duration:.2f} seconds")
        print(f"[INFO] Video resolution: {client.manifest.source_video.size}")
        print(f"[INFO] Audio found: {client.manifest.source_video.audio_found}")
        
    except Exception as e:
        print(f"[ERROR] Error creating VideoClient: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 2: Preprocess Video with custom parameters
    fps = 1 
    print("\nStep 2: Preprocessing video with custom parameters...")
    print("[INFO] Parameters:")
    print("   - Segment length: 30 seconds")
    print(f"   - FPS: {fps} ({1/fps:.0f} frame{'s' if 1/fps != 1 else ''} per second)")
    print("   - Max workers: 5")
    print("   - Allow partial segments: True")
    print("   - Overwrite output: True")

    try:
        manifest_path = client.preprocess_video(
            segment_length=30,  # 30-second segments
            fps=fps,              # 1 frame every 4 seconds
            max_workers=5,      # Use 5 workers for parallel processing
            allow_partial_segments=True,
            overwrite_output=True,
        )
        print(f"[OK] Video preprocessing completed!")
        print(f"[INFO] Manifest saved to: {manifest_path}")

        # Show accurate post-extraction audio state for sanity
        try:
            print(f"[INFO] Audio found (post-preprocess): {client.manifest.source_video.audio_found}")
            if client.manifest.source_audio and client.manifest.source_audio.file_size_mb is not None:
                print(f"[INFO] Extracted audio size: {client.manifest.source_audio.file_size_mb:.2f} MB")
        except Exception:
            pass

    except Exception as e:
        print(f"[ERROR] Error during preprocessing: {e}")
        return
    
    # Step 3: Run Analysis
    print("\nStep 3: Running video analysis...")
    
    # Choose which analysis to run (uncomment the one you want)
    analysis_choice = "sequential_action"  # Options: "action", "sequential_action", "basic", "chapter"
    # RECOMMENDED: sequential_action for synopsis generation (most in-depth output)
    
    try:
        if analysis_choice == "action":
            print("[INFO] Running Action Summary analysis (parallel)...")
            action_config = ActionSummary()
            # You can customize the lens prompt here
            # action_config.system_prompt_lens = "Your custom lens here"
            
            results = client.analyze_video(
                analysis_config=action_config,
                run_async=True,
                max_concurrent_tasks=10
            )
            print("[OK] Action Summary analysis completed!")
            
        elif analysis_choice == "sequential_action":
            print("[INFO] Running Sequential Action Summary analysis (uses previous segments)...")
            print("[INFO] This analysis will generate a comprehensive synopsis with final summary enabled")
            sequential_action_config = SequentialActionSummary()
            # You can customize the number of previous segments to consider
            # sequential_action_config.number_of_previous_results_to_refine = 5
            # You can customize the lens prompt here
            # sequential_action_config.system_prompt_lens = "Your custom lens here"
            
            results = client.analyze_video(
                analysis_config=sequential_action_config,
                run_async=False  # Sequential analysis must run synchronously
            )
            print("[OK] Sequential Action Summary analysis completed!")
            
        elif analysis_choice == "basic":
            print("[INFO] Running Basic Summary analysis...")
            basic_config = BasicSummary()
            
            results = client.analyze_video(
                analysis_config=basic_config,
                run_async=True
            )
            print("[OK] Basic Summary analysis completed!")
            
        elif analysis_choice == "chapter":
            print("[INFO] Running Chapter Analysis...")
            chapter_config = ChapterAnalysis()
            
            results = client.analyze_video(
                analysis_config=chapter_config,
                run_async=False  # Chapter analysis runs sequentially
            )
            print("[OK] Chapter Analysis completed!")
            
        else:
            print(f"[ERROR] Unknown analysis choice: {analysis_choice}")
            return
            
        print(f"\n[INFO] Analysis results saved to output directory")
        print(f"[INFO] - Action summary: _{analysis_choice}.json")
        print(f"[INFO] - Raw diarized transcript: _diarized_transcript.json (if audio was available)")
        print(f"[INFO] - Formatted transcript: _formatted_transcript.json (if audio was available)")
        
        # Display final summary if available
        if hasattr(client.manifest, 'final_summary') and client.manifest.final_summary:
            print("\n" + "=" * 60)
            print("FINAL SUMMARY")
            print("=" * 60)
            print(client.manifest.final_summary)
        
    except Exception as e:
        print(f"[ERROR] Error during analysis: {e}")
        return
    
    print("\n" + "=" * 60)
    print("[SUCCESS] Video analysis completed successfully!")
    print("=" * 60)


def setup_instructions():
    """
    Print setup instructions for the user.
    """
    print("""
SETUP INSTRUCTIONS:

1. Environment Variables:
   Copy samples/samples.env to .env and fill in your Azure OpenAI credentials:
   
   cp samples/samples.env .env
   
   Then edit .env with your actual API keys and endpoints.

2. Dependencies:
   Install the package in development mode:
   
   pip install -e .

3. FFmpeg:
   Make sure FFmpeg is installed and available in your PATH.

4. Video Path:
   Update the 'video_path' variable in this script with your actual video file path.

5. Run:
   python main.py
""")


if __name__ == "__main__":
    # Check if .env file exists
    if not os.path.exists(".env"):
        print("[ERROR] .env file not found!")
        setup_instructions()
        sys.exit(1)
    
    # Check if video path is still the placeholder
    video_path = r"C:\Users\Admin\Desktop\support partners\Q4\MBC\cobrapy-main\testVideos\3000021916_7704974000.mp4"
    if not os.path.exists(video_path):
        print("[ERROR] Please update the video_path variable in main.py with your actual video file path!")
        setup_instructions()
        sys.exit(1)
    
    main()
