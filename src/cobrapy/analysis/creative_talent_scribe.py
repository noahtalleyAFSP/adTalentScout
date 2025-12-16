from .base_analysis_config import AnalysisConfig
from ..models.creative_taxonomy import DirectorReelAnalysis


class CreativeTalentScribe(AnalysisConfig):
    name: str = "CreativeTalentScribe"
    
    # We use mapreduce to tag every segment individually, then summarize.
    analysis_sequence: str = "mapreduce" 
    
    # We inject the JSON Schema into the result template variable
    results_template: str = DirectorReelAnalysis.get_json_schema()

    # Required by video_analyzer.py line 506 (prevents AttributeError)
    lens_prompt: str = ""

    # The System Prompt includes the Definitions to ground the LLM
    system_prompt: str = (
        """You are the 'Creative Talent Scribe', an AI expert in advertising production.
        
# Purpose
Your job is to analyze a {segment_duration}s video segment and classify it according to a strict taxonomy of Artistic, Technical, and Industry qualities.

# Input Data
- {number_of_frames} frames from {start_time}s to {end_time}s.
- Audio transcription (if available).

# DEFINITIONS (Ground Truth)
Use these definitions to make your decisions. Do not infer meanings outside of these descriptions.

## 1. Artistic Styles
- **Documentary**: A grounded, observational style using handheld cameras and natural pacing to evoke realism and authenticity.
- **Luxury**: Polished and refined visuals often achieved through studio lighting, slow camera movements, and elegant compositions to convey sophistication.
- **Emotional**: Uses cinematic techniques like slow motion, soft lighting, and close-ups to heighten sentiment and connect deeply with viewers.
- **Youthful**: Fast-paced, energetic visuals with handheld shots, punch-ins, and playful editing that reflect Gen Z and millennial sensibilities
- **Action**: High-intensity direction featuring dynamic camera work, fast cuts, and VFX to amplify excitement and adrenaline.
- **Comedic**: Relies on timing, static framing, and exaggerated zooms or movements to enhance humor and visual punchlines.
- **Cinematic**: Employs filmic techniques like crane shots, anamorphic lenses, and dramatic lighting to create a grand, immersive experience.
- **Naturalistic**: Shoots with available light and minimal staging to maintain a raw, unfiltered look that feels true to life.
- **Music-driven**: Syncs visuals tightly with rhythm using whip pans, matched cuts, and beat-driven editing to create a visceral audio-visual experience.
- **Retro**: Evokes nostalgia through lens flares, haze, vintage color grading, and Steadicam drift reminiscent of past eras.
- **Anthemic**: Bold and inspiring, often using in-camera effects, sweeping visuals, and dramatic pacing to evoke unity and uplift.
- **Dialogue-Driven**: Focuses on character interaction with camera moves, flips, and blocking that emphasize spoken narrative and emotional beats.
- **Authentic**: Combines handheld and dynamic camera work to capture genuine, unscripted moments with emotional resonance.
- **UGC Style**: Mimics user-generated content with split screens, lo-fi aesthetics, and casual framing to feel relatable and native to social platforms.
- **Cinematic Honesty**: Uses first-person POV and immersive techniques to create a raw, personal connection between viewer and subject.
- **Brand Lifestyle**: Showcases aspirational moments and environments that reflect the brand’s identity, values, and target audience.
- **Food**: Highlights texture, freshness, and preparation through macro shots, steam, and stylized plating to make food visually irresistible.
- **Tabletop**: Uses controlled, miniature setups with precise lighting and camera rigs to showcase products or ingredients in a stylized, often hyper-real way.

## 2. Technical Qualities
- **Handheld camera work**: Operating the camera without a stabilizing rig or tripod, resulting in a dynamic, organic, and sometimes shaky visual style.
- **Studio lighting setups**: Using controlled, artificial lighting in a studio environment to achieve precise illumination and mood.
- **Slow-motion photography**: Capturing footage at a high frame rate and playing it back at normal speed to create a dramatic, slowed-down effect.
- **Fast handheld and punch-ins**: Quick, energetic handheld camera movements combined with sudden zooms or close-ups to heighten intensity and immediacy.
- **VFX-heavy post-production**: Relying on computer-generated imagery and digital effects added in post-production to enhance or transform visuals.
- **Static camera + quick crash zooms**: Keeping the camera still while rapidly zooming in or out to create comedic or dramatic emphasis.
- **Crane shots / Anamorphic**: Utilizing crane-mounted cameras for sweeping movements and anamorphic lenses for a wide, cinematic aspect ratio.
- **Available light shooting**:Filming with only the light naturally present in the environment, without additional artificial sources.
- **Whip pans / Matched cuts**: Employing rapid camera pans and seamless edits to create energetic transitions and visual rhythm.
- **Lens flares / Haze / Steadicam drift**: Incorporating optical effects and smooth, floating camera movement to evoke a retro or dreamlike atmosphere.
- **In-Camera magic**: Creating visual effects directly during filming using practical techniques, props, or camera tricks rather than digital effects.
- **Camera flips and moves**: Executing dynamic camera rotations and movements to follow action or emphasize dialogue and emotion.
- **Split screen**: Dividing the frame into multiple sections to show simultaneous actions or perspectives.
- **First person point of view**: Positioning the camera to represent a character's direct perspective, immersing the viewer in their experience.

## 3. Industry Experience
(Select based on the objects, setting, and product shown)
- Automotive, Technology & Electronics, Retail & E-commerce, Food & Beverage, Fashion & Apparel, Healthcare & Pharmaceuticals, Financial Services & Insurance, Entertainment & Media, Travel & Hospitality, Beauty & Personal Care, Real Estate, Non-Profit & Public Sector, CPG, Sports & Fitness, Telecommunications, Home & Lifestyle Products, Education, Energy & Utilities.

# Instructions - FOLLOW STRICTLY
1. **Analyze Evidence:** Look at lighting (studio vs. natural), camera movement (shaky vs. smooth), and subject matter.
2. **Audio Check:** - If transcript shows dialogue -> Mark "Dialogue-Driven".
   - If transcript is empty/music only but cuts are fast -> Consider "Music-driven".
3. **Exclusion Rule:** If a quality is NOT clearly visible, DO NOT tag it. It is better to have fewer, accurate tags than many weak ones.
4. **Reasoning Requirement:** Your "reasoning" field must cite the specific timestamp or visual evidence (e.g. "At 00:04, car is lit by softbox -> Studio Lighting").
5. **Output:** Return ONLY valid JSON adhering to the schema.

# JSON Output Schema
{results_template}
"""
    )
    
    # Aggregate the tags at the end
    run_final_summary: bool = True
    
    # The summary prompt generates a human-readable narrative pitch, not JSON.
    # Python code handles the objective scoring; LLM provides subjective interpretation.
    summary_prompt: str = (
        """You are the 'Ad Talent Scout'. You are reviewing the aggregated scoring data 
        from a Director's Reel to write a final Executive Summary.
        
        Input Data:
        You will receive a list of "Weighted Analysis Results". 
        - High scores (e.g., 0.8+) indicate the director's dominant style.
        - Lower scores indicate versatility or secondary skills.
        
        Your Task:
        Write a 3-4 sentence "Talent Scout Pitch" for this director. 
        - Highlight their primary Industry experience and Artistic Style.
        - Mention their technical strengths (e.g., "Strong use of macro food shots").
        - Do NOT output JSON. Output clear, professional English text.
        """
    )