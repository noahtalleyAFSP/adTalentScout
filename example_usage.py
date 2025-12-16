#!/usr/bin/env python3
"""
CobraPy Example Usage Script

This script shows how to use CobraPy with different video paths and analysis types.
"""

import sys
import os
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from cobrapy import VideoClient
from cobrapy.analysis import ActionSummary, BasicSummary, SequentialActionSummary
from cobrapy.analysis.chapter_summary import ChapterAnalysis


def analyze_video_example(video_path: str, analysis_type: str = "sequential_action"):
    """
    Example function to analyze a video with custom parameters.
    
    Args:
        video_path: Path to the video file
        analysis_type: Type of analysis ("action", "sequential_action", "basic", or "chapter")
    """
    print(f"Analyzing video: {video_path}")
    print(f"Analysis type: {analysis_type}")
    
    # Step 1: Create VideoClient
    try:
        client = VideoClient(video_path=video_path)
        print(f"✅ Video loaded: {client.manifest.name}")
        print(f"📊 Duration: {client.manifest.source_video.duration:.2f}s")
    except Exception as e:
        print(f"❌ Error loading video: {e}")
        return None
    
    # Step 2: Preprocess with your requested parameters
    try:
        manifest_path = client.preprocess_video(
            segment_length=30,  # 30-second segments
            fps=1,              # 1 frame per second
            max_workers=5,      # 5 parallel workers
            allow_partial_segments=True,
            overwrite_output=True,
        )
        print(f"✅ Preprocessing completed: {manifest_path}")
    except Exception as e:
        print(f"❌ Error during preprocessing: {e}")
        return None
    
    # Step 3: Run analysis
    try:
        if analysis_type == "action":
            config = ActionSummary()
            results = client.analyze_video(config, run_async=True, max_concurrent_tasks=10)
        elif analysis_type == "sequential_action":
            config = SequentialActionSummary()
            # Customize how many previous segments to consider
            config.number_of_previous_results_to_refine = 3
            results = client.analyze_video(config, run_async=False)  # Sequential must be sync
        elif analysis_type == "basic":
            config = BasicSummary()
            results = client.analyze_video(config, run_async=True)
        elif analysis_type == "chapter":
            config = ChapterAnalysis()
            results = client.analyze_video(config, run_async=False)
        else:
            print(f"❌ Unknown analysis type: {analysis_type}")
            return None
            
        print(f"✅ Analysis completed!")
        return results
        
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        return None


def main():
    """
    Main function with example usage patterns.
    """
    print("CobraPy Example Usage")
    print("=" * 40)
    
    # Example 1: Windows path format
    windows_video = r"C:\Users\Admin\Videos\sample_video.mp4"
    
    # Example 2: Unix/Mac path format
    unix_video = "/home/user/videos/sample_video.mp4"
    
    # Example 3: Relative path
    relative_video = "videos/sample_video.mp4"
    
    # Choose which example to run (update the path as needed)
    video_path = windows_video  # Change this to your actual video path
    
    # Check if file exists
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        print("Please update the video_path variable with a valid video file.")
        return
    
    # Run analysis
    results = analyze_video_example(video_path, "sequential_action")
    
    if results:
        print("\n🎉 Analysis completed successfully!")
        print("Check the output directory for results files.")


if __name__ == "__main__":
    main()
