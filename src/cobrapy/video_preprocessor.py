import os
import json
import time
import math
import numpy as np
import psutil
import subprocess
import cv2  # <--- ADDED THIS IMPORT
from scenedetect import detect, ContentDetector
from typing import Union, Type
import concurrent.futures

from .models.video import VideoManifest, Segment
from .models.environment import CobraEnvironment
from .cobra_utils import (
    get_elapsed_time,
    generate_transcript, 
    parse_transcript,   
    format_transcript_with_speakers,
    identify_language,  
    write_video_manifest,
    extract_base_audio,
    segment_and_extract,
    prepare_outputs_directory,
)

# ... (Helper _to_serializable_transcript remains the same) ...
def _to_serializable_transcript(t):
    if t is None: return None
    if isinstance(t, dict): return t
    try: return t.model_dump()
    except: pass
    return str(t)

class VideoPreProcessor:
    def __init__(self, video_manifest: Union[str, VideoManifest], env: CobraEnvironment):
        self.manifest = video_manifest
        self.env = env

    def _get_video_duration(self, path):
        """Calculates duration using OpenCV if metadata is missing."""
        try:
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                return 0.0
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.release()
            if fps > 0:
                return frame_count / fps
        except Exception as e:
            print(f"[WARN] Could not calculate duration: {e}")
        return 0.0

    def preprocess_video(
        self,
        output_directory: str = None,
        segment_length: int = 10,
        fps: float = 0.33,
        generate_transcripts_flag: bool = True,
        max_workers: int = None,
        trim_to_nearest_second=False,
        allow_partial_segments=True,
        overwrite_output=False,
    ) -> str:
        start_time = time.time()
        print(f"({get_elapsed_time(start_time)}s) Preprocessing video {self.manifest.name}")

        # Validate video manifest
        if not isinstance(self.manifest, VideoManifest):
            raise ValueError("Video manifest is not defined.")

        # --- FIX: Ensure Duration Exists ---
        if not self.manifest.source_video.duration:
            print(f"({get_elapsed_time(start_time)}s) Duration missing. Calculating...")
            duration = self._get_video_duration(self.manifest.source_video.path)
            self.manifest.source_video.duration = duration
            print(f"({get_elapsed_time(start_time)}s) Duration calculated: {duration:.2f}s")
        # -----------------------------------

        # Validate processing parameters
        if fps is None or fps <= 0:
            raise ValueError("'fps' must be a positive number")

        if segment_length is None or segment_length <= 0:
            raise ValueError("'segment_length' must be a positive number")
        elif segment_length > float(self.manifest.source_video.duration):
            print("Segment length is longer than the video duration. Setting to video duration.")
            segment_length = float(self.manifest.source_video.duration)

        # Set processing parameters
        print(f"({get_elapsed_time(start_time)}s) Setting processing parameters...")
        self.manifest.processing_params.fps = fps
        self.manifest.processing_params.segment_length = segment_length
        self.manifest.processing_params.generate_transcript_flag = generate_transcripts_flag
        self.manifest.processing_params.trim_to_nearest_second = trim_to_nearest_second
        self.manifest.processing_params.allow_partial_segments = allow_partial_segments

        # Prepare the output directory
        print(f"({get_elapsed_time(start_time)}s) Preparing output directory")
        if output_directory is not None:
            self.manifest.processing_params.output_directory = prepare_outputs_directory(
                file_name=self.manifest.name,
                output_directory=output_directory,
                frames_per_second=fps,
                segment_length=segment_length,
                overwrite_output=overwrite_output,
            )
        else:
             self.manifest.processing_params.output_directory = prepare_outputs_directory(
                file_name=self.manifest.name,
                segment_length=segment_length,
                frames_per_second=fps,
                overwrite_output=overwrite_output,
            )

        # Generate the segments
        print(f"({get_elapsed_time(start_time)}s) Generating segments...")
        self._generate_segments()
        
        if max_workers is None:
            cpu_count = psutil.cpu_count(logical=False) or 1
            memory = psutil.virtual_memory().total / (1024**3)
            max_workers = min(cpu_count, int(memory // 2))

        # Extract audio
        if self.manifest.processing_params.generate_transcript_flag:
            print(f"({get_elapsed_time(start_time)}s) Extracting audio...")
            try:
                self._extract_audio(max_workers)
                print(f"({get_elapsed_time(start_time)}s) Audio extraction and transcription completed.")
            except Exception as e:
                print(f"({get_elapsed_time(start_time)}s) Audio processing failed: {e}")
                self.manifest.processing_params.generate_transcript_flag = False

        # Process segments
        print(f"({get_elapsed_time(start_time)}s) Processing segments...")
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = []
            for i, segment in enumerate(self.manifest.segments):
                if segment.processed: continue
                futures.append(executor.submit(self._preprocess_segment, segment=segment, index=i))

            for future in concurrent.futures.as_completed(futures):
                i, updated_segment, res = future.result()
                self.manifest.segments[i] = updated_segment
                self.manifest.segments[i].processed = res

        print(f"({get_elapsed_time(start_time)}s) All segments pre-processed")

        # Consistency Check
        for segment in self.manifest.segments:
            if len(segment.segment_frames_file_path) != len(segment.segment_frame_time_intervals):
                min_len = min(len(segment.segment_frames_file_path), len(segment.segment_frame_time_intervals))
                segment.segment_frames_file_path = segment.segment_frames_file_path[:min_len]
                segment.segment_frame_time_intervals = segment.segment_frame_time_intervals[:min_len]

        write_video_manifest(self.manifest)
        return self.manifest.video_manifest_path

    # ... The rest of the methods (_generate_segments, _preprocess_segment, _extract_audio) remain exactly as you had them ...
    # (Just make sure to keep the indentation correct for the rest of the file)
    
    def _generate_segments(self):
        """
        Generates segments based on Scene Detection, falling back to 
        fixed intervals if scene detection fails or returns too few scenes.
        """
        video_path = self.manifest.source_video.path
        print(f"Detecting scenes in {os.path.basename(video_path)}...")
        
        try:
            # Detect scenes (threshold 27 is a good balance)
            scene_list = detect(video_path, ContentDetector(threshold=27.0))
            
            # If valid scenes found
            if len(scene_list) > 1:
                print(f"Found {len(scene_list)} natural scenes.")
                
                # Update metadata
                self.manifest.segment_metadata = self.manifest.segment_metadata.model_copy(
                    update={"effective_duration": self.manifest.source_video.duration, "num_segments": len(scene_list)}
                )

                for i, scene in enumerate(scene_list):
                    start = scene[0].get_seconds()
                    end = scene[1].get_seconds()
                    
                    # Enforce minimum segment length (e.g., 2 seconds)
                    if (end - start) < 2.0: continue
                    
                    self._create_segment_entry(i, start, end)
                return
                
        except Exception as e:
            print(f"Scene detection failed ({e}). Falling back to fixed segmentation.")

        # Fallback: Original fixed interval logic
        video_duration = float(self.manifest.source_video.duration)
        segment_length = self.manifest.processing_params.segment_length
        analysis_fps = self.manifest.processing_params.fps
        trim_to_nearest_second = self.manifest.processing_params.trim_to_nearest_second
        allow_partial_segments = self.manifest.processing_params.allow_partial_segments

        if trim_to_nearest_second:
            effective_duration = math.floor(video_duration)
        else:
            effective_duration = video_duration

        if allow_partial_segments:
            num_segments = math.ceil(effective_duration / segment_length)
        else:
            num_segments = math.floor(effective_duration / segment_length)

        num_segments = int(num_segments)

        self.manifest.segment_metadata = self.manifest.segment_metadata.model_copy(
            update={"effective_duration": effective_duration, "num_segments": num_segments}
        )

        for i in range(num_segments):
            start_time = i * segment_length
            end_time = min((i + 1) * segment_length, effective_duration)
            self._create_segment_entry(i, start_time, end_time)

    def _create_segment_entry(self, i, start_time, end_time):
        segment_duration = end_time - start_time
        analysis_fps = self.manifest.processing_params.fps

        min_duration_for_frame = 1.0 / analysis_fps
        if segment_duration < min_duration_for_frame:
            return

        number_of_frames_in_segment = math.ceil(segment_duration * analysis_fps)
        segment_frames_times = np.linspace(start_time, end_time, number_of_frames_in_segment, endpoint=False)
        segment_frames_times = [round(x, 2) for x in segment_frames_times]

        segment_name = f"seg{i+1}_start{start_time:.2f}s_end{end_time:.2f}s"
        output_directory = self.manifest.processing_params.output_directory
        segment_folder_path = os.path.join(output_directory, segment_name)
        os.makedirs(segment_folder_path, exist_ok=True)

        self.manifest.segments.append(
            Segment(
                segment_name=segment_name,
                segment_folder_path=segment_folder_path,
                start_time=start_time,
                end_time=end_time,
                segment_duration=segment_duration,
                number_of_frames=number_of_frames_in_segment,
                segment_frame_time_intervals=segment_frames_times,
                processed=False,
            )
        )

    def _preprocess_segment(self, segment: Segment, index: int):
        # ... (Copy logic from your file - no changes needed here) ...
        stop_watch_time = time.time()
        create_transcript_flag = self.manifest.processing_params.generate_transcript_flag
        print(f"**Segment {index} {segment.segment_name} - beginning processing. Transcripts: {create_transcript_flag}")

        try:
            input_video_path = self.manifest.source_video.path
            segment_path = segment.segment_folder_path
            start_time = segment.start_time
            end_time = segment.end_time
            fps = self.manifest.processing_params.fps

            frames_dir = os.path.join(segment_path, "frames")
            os.makedirs(frames_dir, exist_ok=True)
            segment_video_path = os.path.join(segment_path, "segment.mp4")
            
            # Using the imported utility
            segment_and_extract(start_time, end_time, input_video_path, segment_path, frames_dir, fps)

            frame_files = sorted(os.listdir(frames_dir))
            number_of_frames = len(frame_files)
            frame_times = [round(start_time + n / fps, 2) for n in range(number_of_frames)]

            for i, (frame_file, frame_time) in enumerate(zip(frame_files, frame_times)):
                old_path = os.path.join(frames_dir, frame_file)
                new_filename = f"frame_{i}_{frame_time}s.jpg"
                new_path = os.path.join(frames_dir, new_filename)
                os.rename(old_path, new_path)
                segment.segment_frames_file_path.append(new_path)

            os.remove(segment_video_path)
            print(f"**Segment {index} {segment.segment_name} - extracted and renamed frames in {get_elapsed_time(stop_watch_time)}")

            if create_transcript_flag:
                try:
                    global_tx = self.manifest.audio_transcription
                    if global_tx:
                        segment.transcription = parse_transcript(
                            transcripton_object=global_tx,
                            start_time=start_time,
                            end_time=end_time,
                        )
                except Exception as e:
                    print(f"[WARN] Could not derive transcript for {segment.segment_name}: {e}")

            return index, segment, True
        except Exception as e:
            print(f"Error processing segment {segment.segment_name}: {e}")
            return index, segment, False

    def _extract_audio(self, max_workers: int):
        # ... (Copy logic from your file - no changes needed here) ...
        s_time = time.time()
        if self.env.batch_speech is None:
            self.manifest.processing_params.generate_transcript_flag = False
            return

        audio_path = os.path.join(
            self.manifest.processing_params.output_directory,
            f"{os.path.splitext(self.manifest.name)[0]}.wav",
        )
        extract_base_audio(self.manifest.source_video.path, audio_path)

        try:
            if os.path.getsize(audio_path) == 0:
                self.manifest.source_video.audio_found = False
                self.manifest.processing_params.generate_transcript_flag = False
                return
        except OSError:
             self.manifest.source_video.audio_found = False
             self.manifest.processing_params.generate_transcript_flag = False
             return

        audio_file_size_mb = os.path.getsize(audio_path) / (1024 * 1024)
        self.manifest.source_video.audio_found = True
        self.manifest.source_audio.path = audio_path
        self.manifest.source_audio.file_size_mb = audio_file_size_mb
        
        try:
            identified_language = identify_language(audio_file_path=audio_path, env=self.env)
            self.manifest.source_audio.identified_language = identified_language
            
            transcript_json = generate_transcript(
                audio_file_path=audio_path,
                env=self.env,
                locale=identified_language
            )
            self.manifest.audio_transcription = transcript_json

            if transcript_json:
                tx_path = os.path.join(self.manifest.processing_params.output_directory, "_audio_transcript.json")
                with open(tx_path, "w", encoding="utf-8") as f:
                    json.dump(transcript_json, f, ensure_ascii=False, indent=2)
                self.manifest.source_audio.transcript_path = tx_path
                
                formatted_transcript = format_transcript_with_speakers(transcript_json)
                if formatted_transcript:
                    formatted_tx_path = os.path.join(self.manifest.processing_params.output_directory, "_formatted_transcript.json")
                    with open(formatted_tx_path, "w", encoding="utf-8") as f:
                        json.dump(formatted_transcript, f, ensure_ascii=False, indent=2)

        except Exception as e:
            print(f"[ERROR] Audio processing failed: {e}")
            self.manifest.processing_params.generate_transcript_flag = False