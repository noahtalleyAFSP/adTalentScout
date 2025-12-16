
This document outlines the necessary changes to the current video analysis pipeline to meet the requirements of the "Ad Talent Scout" proposal. Tasks are ranked from lowest complexity (configuration changes) to highest complexity (architectural changes).

## Level 1: Low Complexity (Prompt & Schema Updates)

_These items can be addressed immediately by modifying the System Prompt and Output Schema. No changes to the video processing pipeline are required._

### 1. Industry Classification

- **Requirement:** Tag videos with industries such as "Automotive," "Food & Beverage," or "Fashion."
    
- **Feasibility:** High. Multimodal LLMs are highly effective at identifying objects (cars, food) and context from transcriptions.
    
- **Action:** Add the 18 specific industries from Appendix B to the prompt instructions as a multi-select field.
    

### 2. Dialogue-Driven Analysis

- **Requirement:** Identify the "Dialogue-Driven" artistic quality.
    
- **Feasibility:** High. This can be determined programmatically using the existing transcription data.
    
- **Action:** Implement a logic check: if the word count per minute exceeds a threshold or speaker diarization indicates frequent turn-taking, apply this tag automatically.
    

### 3. Static Artistic Styles

- **Requirement:** Identify styles such as "Retro," "Black & White," "UGC Style," or "Split Screen."
    
- **Feasibility:** High. These qualities are visible in individual static frames.
    
- **Action:** Define these visual traits in the system prompt (e.g., "Split Screen: Frame is divided into multiple distinct sections") so the LLM can identify them in the extracted frames.
    

## Level 2: Medium Complexity (Logic Refinement)

_These items require tuning the extraction parameters or adding intermediate logic steps._

### 4. Technical Qualities: Lighting & Framing

- **Requirement:** Distinguish between "Studio Lighting" and "Available Light," or identify "Anamorphic" visuals.
    
- **Feasibility:** Medium. LLMs may confuse high-quality natural light with studio setups.
    
- **Action:** Provide "few-shot" examples in the prompt to calibrate the model. Ensure the frame resolution is high enough to detect specific aspect ratios or lens artifacts (like anamorphic lens flares).
    

### 5. Handling Multi-Segment Reels

- **Requirement:** Accurate classification of a "Director's Reel" that may contain multiple distinct commercials (e.g., a car ad followed by a food ad).
    
- **Feasibility:** Medium. Averaging insights across unrelated segments will dilute the accuracy.
    
- **Action:** Implement scene change detection (e.g., PySceneDetect) to process distinct scenes individually, rather than using a fixed time duration (`Y` seconds). The results can then be aggregated.
    

## Level 3: High Complexity (Architectural Changes)

_These items may require changing the "Frame Extraction" approach or introducing secondary models._

### 6. Temporal & Motion Detection

- **Requirement:** Identify specific camera moves defined in the proposal: **Whip pans**, **Match cuts**, **Crash zooms**, **Slow-motion**, and **Steadicam drift**.
    
- **Feasibility:** Low (with current architecture). An LLM cannot see motion in a single static frame; it requires temporal context. A low sampling rate (e.g., 1 frame per 5 seconds) will miss transient actions like a "Whip pan."
    
- **Action:**
    
    - **Option A:** Significantly increase sampling rate (e.g., to 4+ FPS) and pass image sequences to the model.
        
    - **Option B:** Integrate a lightweight computer vision model (optical flow) specifically to detect camera motion types before sending data to the LLM.
        

### 7. Subjective Style Definitions

- **Requirement:** Distinguish between highly overlapping labels such as "Emotional," "Cinematic," and "Anthemic."
    
- **Feasibility:** Medium-Low. Without strict definitions, the model may apply generic tags (like "Cinematic") to almost every high-quality video.
    
- **Action:** Create a strict "Evaluation Framework." You will need to manually grade the AI's output against the definitions in Appendix B and iteratively refine the prompt constraints (e.g., "Only tag 'Anthemic' if the audio contains swelling orchestral music and crowd imagery").