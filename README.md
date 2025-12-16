# Ad Talent Scout

**A comprehensive AI-powered director discovery and classification system for advertising agencies.**

## Table of Contents
- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Key Features](#key-features)
- [Installation & Setup](#installation--setup)
- [Usage Guide](#usage-guide)
- [Data Flow](#data-flow)
- [Technical Components](#technical-components)
- [Taxonomy Reference](#taxonomy-reference)
- [Output Formats](#output-formats)
- [Troubleshooting](#troubleshooting)

---

## Overview

Ad Talent Scout is an enterprise-grade system that analyzes director portfolios (videos, resumes, images, audio) and automatically tags them with standardized industry, artistic, and technical qualities. This enables advertising agencies to:

- **Search directors** by style (e.g., "Luxury Automotive with Slow-motion")
- **Match briefs** to directors based on objective, LLM-analyzed attributes
- **Build searchable libraries** from heterogeneous assets (MP4s, PDFs, PNGs, WAVs)

### Core Technology Stack
- **Azure OpenAI (GPT-4o / GPT-5)**: Multi-modal analysis via Responses API
- **Azure Cognitive Services**: Speech-to-Text with diarization, Document Intelligence OCR
- **Azure Storage**: Batch transcription blob management
- **Python Async/Await**: Parallel segment processing for speed
- **Pydantic Models**: Strict schema enforcement for LLM outputs

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    INGESTION PIPELINE                        │
│  (ingest_library.py)                                         │
└─────────────────────────────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
   ┌─────────┐         ┌─────────┐        ┌─────────┐
   │ VIDEO   │         │DOCUMENT │        │IMAGE/   │
   │.mp4/.mov│         │.pdf/.txt│        │AUDIO    │
   └─────────┘         └─────────┘        └─────────┘
        │                   │                   │
        ▼                   ▼                   ▼
┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│VideoPreProc  │   │DocumentProc  │   │ImageProc /   │
│- Segment     │   │- OCR Extract │   │AudioProc     │
│- Transcribe  │   │- LLM Parse   │   │- Vision API  │
│- Extract     │   │              │   │- Speech API  │
│  Frames      │   │              │   │              │
└──────────────┘   └──────────────┘   └──────────────┘
        │                   │                   │
        ▼                   ▼                   ▼
┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│VideoAnalyzer │   │DocumentScribe│   │TalentScribe  │
│- Per-segment │   │Schema:       │   │(Modified for │
│  LLM calls   │   │ industries   │   │ single-frame)│
│- Aggregate   │   │ artistic     │   │              │
│  tags        │   │ technical    │   │              │
└──────────────┘   └──────────────┘   └──────────────┘
        │                   │                   │
        └───────────────────┼───────────────────┘
                            ▼
                 ┌─────────────────────┐
                 │ MASTER SEARCH INDEX │
                 │ (master_search_index │
                 │  .json)              │
                 │                      │
                 │ Unified Tags:        │
                 │ - artistic_qualities │
                 │ - technical_qualities│
                 │ - industry_experience│
                 │ - keywords (combined)│
                 └─────────────────────┘
```

---

## Key Features

### 1. **Multi-Asset Support**
- **Video** (.mp4, .mov, .avi, .mkv): Frame extraction + audio transcription + vision analysis
- **Documents** (.pdf, .docx, .txt): OCR + LLM-based resume parsing
- **Images** (.jpg, .png, .webp): Single-frame vision analysis
- **Audio** (.wav, .mp3, .m4a): Transcription + dialogue/music detection

### 2. **Standardized Taxonomy** (Appendix B)
All outputs conform to a strict vocabulary:
- **18 Artistic Styles**: Documentary, Luxury, Emotional, Youthful, Action, Comedic, Cinematic, etc.
- **14 Technical Qualities**: Handheld, Slow-motion, VFX, Crane shots, Anamorphic, etc.
- **17 Industries**: Automotive, Technology, Retail, Food & Beverage, Fashion, etc.

### 3. **Robust LLM Integration**
- **Responses API**: Uses OpenAI's structured output format with reasoning
- **Retry Logic**: Exponential backoff (via `tenacity`) for rate limits and transient errors
- **Multi-modal Prompts**: Combines text, images, and audio transcripts in a single call

### 4. **Async Processing**
- Video segments analyzed in parallel (configurable concurrency)
- Audio transcription via Azure Batch API (handles long files efficiently)
- Checkpointing: Skips already-analyzed files on re-run

---

## Installation & Setup

### Prerequisites
- **Python 3.10+**
- **FFmpeg** (for video/audio processing)
- **Azure Subscriptions**:
  - Azure OpenAI (GPT-4o or GPT-5 deployment)
  - Azure Speech Services (with Batch Transcription enabled)
  - Azure Document Intelligence
  - Azure Storage Account (for batch speech blob uploads)

### Step 1: Clone and Install Dependencies
```bash
git clone <repository-url>
cd adTalentScout
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2: Configure Environment Variables
Create a `.env` file in the project root:

```env
# Azure OpenAI (Vision)
AZURE_OPENAI_API_KEY=<your-key>
AZURE_OPENAI_ENDPOINT=https://<resource-name>.openai.azure.com/
AZURE_OPENAI_GPT_VISION_DEPLOYMENT=gpt-4o  # or gpt-5
AZURE_OPENAI_API_VERSION=2024-10-01-preview

# Azure Speech Services
AZURE_SPEECH_KEY=<your-key>
AZURE_SPEECH_REGION=eastus2
AZURE_STORAGE_CONNECTION_STRING=<your-blob-connection-string>
AZURE_STORAGE_CONTAINER_NAME=audio-transcripts

# Azure Document Intelligence
AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT=https://<resource-name>.cognitiveservices.azure.com/
AZURE_DOCUMENT_INTELLIGENCE_KEY=<your-key>
```

### Step 3: Verify Setup
Run the connection test script:
```bash
python test_connections.py
```

Expected output:
```
[PASS] CobraEnvironment initialized successfully.
[PASS] Vision Config Loaded
[PASS] Batch Speech Config Loaded
[PASS] Document Intelligence Config Loaded
[PASS] LLM Response received: Confirmed
[PASS] Speech Service connected
[PASS] Document Intelligence successfully processed the image.
```

---

## Usage Guide

### Quick Start: Analyze a Single Video
```python
import asyncio
from run_talent_scout import run_ad_talent_scout_async

async def main():
    result = await run_ad_talent_scout_async("./input_videos/director_reel.mp4")
    print(result["overall_tags"])

asyncio.run(main())
```

### Full Library Ingestion
Process an entire director library with mixed asset types:

```bash
python ingest_library.py
```

**Expected Directory Structure:**
```
POC_Director_Library/
├── Director_A/
│   ├── reel_2024.mp4
│   ├── resume.pdf
│   └── portfolio_image.jpg
├── Director_B/
│   ├── commercial_automotive.mov
│   ├── bio.txt
│   └── audio_demo.wav
```

**Output:**
- Individual analysis files: `<asset>_analysis.json` (saved alongside source files)
- Master index: `master_search_index.json` (unified searchable catalog)

---

## Data Flow

### Video Processing Pipeline

```
1. VIDEO INPUT (example.mp4)
   └─> VideoPreProcessor
       ├─> Segment into 10-second chunks
       ├─> Extract frames at 3 fps per segment
       ├─> Extract full audio track
       ├─> Identify language (comprehensive LID)
       └─> Submit to Azure Batch Transcription API
           ├─> Poll for completion
           └─> Download diarized JSON

2. SEGMENTED ANALYSIS
   └─> VideoAnalyzer
       ├─> For each segment (async):
       │   ├─> Build prompt (system + user)
       │   │   ├─> System: CreativeTalentScribe definitions
       │   │   └─> User: Frames (base64) + transcript
       │   ├─> Call Responses API
       │   └─> Parse JSON output
       └─> Aggregate tags across all segments

3. OUTPUT
   ├─> segment_results (per-segment tags)
   └─> overall_tags (union of all tags)
```

### Document Processing Pipeline

```
1. DOCUMENT INPUT (resume.pdf)
   └─> DocumentProcessor
       ├─> Route based on extension:
       │   ├─> .txt → Read locally
       │   └─> .pdf → Azure Document Intelligence OCR
       └─> Extract raw text

2. LLM ANALYSIS
   └─> DocumentScribe
       ├─> System Prompt: Schema + strict rules
       ├─> User Prompt: Extracted text (25K chars max)
       └─> Call Responses API
           └─> Parse JSON fields:
               ├─> director_name
               ├─> years_experience
               ├─> previous_brands (strict filtering)
               ├─> industries
               ├─> artistic_qualities
               └─> technical_qualities

3. MAPPING LAYER
   └─> document_processor.py
       ├─> Map 'industries' → 'specialties'
       ├─> Map 'previous_brands' → 'brands_worked_with'
       └─> Pass through artistic/technical tags

4. OUTPUT
   └─> ingest_library.py
       └─> Combine into search_document:
           ├─> artistic_qualities
           ├─> technical_qualities
           ├─> industry_experience
           └─> keywords (all lists combined)
```

### Image/Audio Processing

**Images**: Treated as single-frame videos
- Base64 encode → Vision API with `detail: high`
- Apply CreativeTalentScribe prompt (modified for still images)

**Audio**: Transcription-first approach
- Azure Speech → LLM analysis of transcript text
- Focus on "Dialogue-Driven" or "Music-driven" tags
- Visual tags (lighting, camera) ignored

---

## Technical Components

### Core Modules

#### 1. `src/cobrapy/cobra_utils.py`
**Purpose**: Shared utilities and LLM caller

**Key Functions:**
- `call_llm_with_reasoning()`: Responses API wrapper with retry logic
- `extract_text_from_response()`: Parses multi-item API output (skips reasoning steps)
- `generate_transcript()`: Azure Batch Speech submission + polling
- `identify_language()`: Comprehensive LID with Arabic variant detection
- `format_transcript_with_speakers()`: Converts ticks to seconds, adds speaker labels

**Critical Details:**
- Maps `image_url` → `input_image` for Azure compatibility
- Uses `tenacity` for exponential backoff (5 retries, 4-60s waits)
- Supports debug file output for prompt/response inspection

#### 2. `src/cobrapy/video_preprocessor.py`
**Purpose**: Segment videos and extract multimodal features

**Workflow:**
1. Validate manifest (source video metadata)
2. Generate segments (10s default, configurable)
3. Extract frames using FFmpeg (`fps` filter)
4. Extract full audio track (WAV 16kHz mono)
5. Language identification (comprehensive system)
6. Batch transcription (diarization enabled, 1-10 speakers)
7. Save transcript JSON and formatted version

**Key Parameters:**
- `segment_length`: Duration of each chunk (default: 10s)
- `fps`: Frames per second to extract (default: 3.0)
- `generate_transcripts_flag`: Enable/disable audio processing
- `max_workers`: CPU-based parallelization limit

#### 3. `src/cobrapy/video_analyzer.py`
**Purpose**: Analyze video segments with LLM

**Analysis Modes:**
- **MapReduce** (default): Parallel segment analysis → aggregation
- **Refine**: Sequential with context from previous segments

**Critical Methods:**
- `_analyze_segment_list_async()`: Concurrent processing with semaphore
- `_call_llm()`: Converts messages to Responses format
- `_parse_llm_json_response()`: Strips markdown code blocks, loads JSON

**Shim for Backward Compatibility:**
```python
class DummyResponse:
    # Mimics OpenAI Chat response structure
    # Allows existing code to access .choices[0].message.content
```

#### 4. `src/cobrapy/document_processor.py`
**Purpose**: Extract and analyze text documents

**Smart Routing:**
- `.txt` → Local read (bypasses Azure)
- `.pdf`/`.docx` → Azure Document Intelligence (OCR)

**Mapping Layer:**
```python
parsed_data["specialties"] = parsed_data.get("industries", [])
parsed_data["brands_worked_with"] = parsed_data.get("previous_brands", [])
parsed_data["artistic_qualities"] = parsed_data.get("artistic_qualities", [])
parsed_data["technical_qualities"] = parsed_data.get("technical_qualities", [])
```

#### 5. `ingest_library.py`
**Purpose**: Unified ingestion orchestrator

**Asset Routing:**
```python
if ext in VIDEO_EXTENSIONS:
    → run_ad_talent_scout_async()
elif ext in DOC_EXTENSIONS:
    → doc_processor.analyze_document_async()
elif ext in IMAGE_EXTENSIONS:
    → process_image_asset()
elif ext in AUDIO_EXTENSIONS:
    → process_audio_asset()
```

**Master Index Construction:**
```python
flat_entry = {
    "id": filename,
    "director": director_name,
    "type": asset_type,
    "tags": {...},
    "industries": [...],  # Fast filtering
    "styles": [...],       # Fast filtering
    "techs": [...]         # Fast filtering
}
```

---

## Taxonomy Reference

### Artistic Qualities (18 Total)

| Tag | Definition | Visual Indicators |
|-----|-----------|------------------|
| **Documentary** | Grounded, observational style | Handheld camera, natural pacing |
| **Luxury** | Polished and refined | Studio lighting, slow movements |
| **Emotional** | Heightened sentiment | Slow-motion, soft lighting, close-ups |
| **Youthful** | Fast-paced, energetic | Handheld, punch-ins, playful editing |
| **Action** | High-intensity | Dynamic camera work, fast cuts, VFX |
| **Comedic** | Timing-based humor | Static framing, exaggerated zooms |
| **Cinematic** | Grand, immersive | Crane shots, anamorphic lenses |
| **Naturalistic** | Raw, unfiltered | Available light, minimal staging |
| **Music-driven** | Audio-visual sync | Whip pans, matched cuts, beat editing |
| **Retro** | Nostalgic | Lens flares, haze, vintage grading |
| **Anthemic** | Bold and inspiring | In-camera effects, sweeping visuals |
| **Dialogue-Driven** | Character interaction | Camera moves emphasizing speech |
| **Authentic** | Genuine moments | Handheld, dynamic, unscripted feel |
| **UGC Style** | User-generated aesthetic | Split screens, lo-fi, casual framing |
| **Cinematic Honesty** | Raw, personal POV | First-person perspective |
| **Brand Lifestyle** | Aspirational moments | Environments reflecting brand identity |
| **Food** | Texture and freshness | Macro shots, steam, stylized plating |
| **Tabletop** | Product showcase | Miniature setups, controlled lighting |

### Technical Qualities (14 Total)

| Tag | Equipment/Technique |
|-----|-------------------|
| Handheld camera work | No stabilizer/tripod |
| Studio lighting setups | Controlled artificial lights |
| Slow-motion photography | High frame rate capture |
| Fast handheld and punch-ins | Quick movements + zooms |
| VFX-heavy post-production | CGI and digital effects |
| Static camera + quick crash zooms | Still camera + rapid zoom |
| Crane shots / Anamorphic | Crane-mounted camera, wide lenses |
| Available light shooting | Natural/existing light only |
| Whip pans / Matched cuts | Rapid pans, seamless edits |
| Lens flares / Haze / Steadicam drift | Optical effects, smooth floats |
| In-Camera magic | Practical effects during filming |
| Camera flips and moves | Dynamic rotations |
| Split screen | Multiple frame sections |
| First person point of view | Character's direct perspective |

### Industries (17 Total)

Automotive, Technology & Electronics, Retail & E-commerce, Food & Beverage, Fashion & Apparel, Healthcare & Pharmaceuticals, Financial Services & Insurance, Entertainment & Media, Travel & Hospitality, Beauty & Personal Care, Real Estate, Non-Profit & Public Sector, CPG (Consumer Packaged Goods), Sports & Fitness, Telecommunications, Home & Lifestyle Products, Education, Energy & Utilities

---

## Output Formats

### Video Analysis Output
```json
{
  "segments": [
    {
      "artistic_qualities": ["Cinematic", "Luxury"],
      "technical_qualities": ["Crane shots / Anamorphic", "Studio lighting setups"],
      "industry_experience": ["Automotive"],
      "reasoning": "At 00:04, car is lit by softbox (Studio Lighting). At 00:08, crane reveals full vehicle (Crane shot)."
    }
  ],
  "overall_tags": {
    "artistic_qualities": ["Cinematic", "Luxury"],
    "technical_qualities": ["Crane shots / Anamorphic", "Studio lighting setups"],
    "industry_experience": ["Automotive"]
  }
}
```

### Document Analysis Output
```json
{
  "search_document": {
    "director_name": "John Smith",
    "asset_type": "document",
    "file_path": "./POC_Director_Library/Director_A/resume.pdf",
    "tags": {
      "artistic_qualities": ["Documentary", "Emotional"],
      "technical_qualities": ["Handheld camera work"],
      "industry_experience": ["Automotive", "Technology"],
      "keywords": ["Documentary", "Emotional", "Handheld camera work", "Automotive", "Technology", "Nike", "Apple"]
    },
    "summary": "Experience: 10+ years. Awards: Cannes Lion, Clio"
  },
  "raw_analysis": {
    "director_name": "John Smith",
    "years_experience": "10+",
    "previous_brands": ["Nike", "Apple"],
    "awards": ["Cannes Lion", "Clio"],
    "industries": ["Automotive", "Technology"],
    "artistic_qualities": ["Documentary", "Emotional"],
    "technical_qualities": ["Handheld camera work"]
  }
}
```

### Master Search Index
```json
{
  "generated_at": "2025-12-04T10:30:00Z",
  "total_assets": 42,
  "assets": [
    {
      "id": "director_reel.mp4",
      "director": "Director_A",
      "type": "video",
      "last_updated": "2025-12-04T10:25:00Z",
      "path": "./POC_Director_Library/Director_A/director_reel.mp4",
      "tags": { /* full tags object */ },
      "industries": ["Automotive", "Fashion"],
      "styles": ["Luxury", "Cinematic"],
      "techs": ["Crane shots / Anamorphic"]
    }
  ]
}
```

---

## Troubleshooting

### Common Issues

#### 1. **"Invalid value: image_url" Error**
**Cause**: Responses API requires `input_image` instead of `image_url`

**Fix**: Already applied in `cobra_utils.py`:
```python
elif item.get("type") == "image_url":
    new_item = item.copy()
    new_item["type"] = "input_image"  # ← Critical mapping
    converted_content.append(new_item)
```

#### 2. **Empty Tags in Document Output**
**Cause**: Mapping layer not extracting fields from LLM response

**Fix**: Verify `document_processor.py` includes:
```python
parsed_data["artistic_qualities"] = parsed_data.get("artistic_qualities", [])
parsed_data["technical_qualities"] = parsed_data.get("technical_qualities", [])
```

And `ingest_library.py` uses:
```python
artistic = analysis.get("artistic_qualities", [])
technical = analysis.get("technical_qualities", [])
```

#### 3. **Transcription Job Fails with "InvalidRequest"**
**Cause**: `timeToLiveHours` < 6 or malformed SAS URL

**Fix**: Ensure in `generate_transcript()`:
```python
"properties": {
    "timeToLiveHours": 24,  # Must be >= 6
}
```

#### 4. **"No languages detected, defaulting to ar-EG"**
**Cause**: Silent audio or no speech content

**Fix**: This is normal for test files. Real videos will detect correctly.

#### 5. **Rate Limit Errors (429)**
**Cause**: Too many concurrent LLM calls

**Fix**: Adjust concurrency in `run_talent_scout.py`:
```python
results = await analyzer._analyze_segment_list_async(config, max_concurrent_tasks=3)
```

Or rely on `tenacity` retry logic (already enabled).

---

## Performance Optimization

### Speed Tips
1. **Reduce FPS**: Lower frame extraction rate (e.g., 1.0 fps instead of 3.0)
2. **Increase Segment Length**: Fewer segments = fewer LLM calls (e.g., 15s instead of 10s)
3. **Skip Transcription**: Set `generate_transcripts_flag=False` for visual-only analysis
4. **Checkpoint**: Re-run `ingest_library.py` safely (skips existing `_analysis.json` files)

### Cost Optimization
- **Use GPT-4o instead of GPT-5**: Lower cost per token
- **Reduce max_output_tokens**: Default 100K is overkill for JSON
- **Batch Processing**: Process videos in off-peak hours to avoid throttling

---

## Advanced Configuration

### Custom Taxonomy Extension
To add new artistic styles:

1. **Update Schema** (`src/cobrapy/models/creative_taxonomy.py`):
```python
artistic_qualities: List[str] = Field(
    default=[], 
    description="... + MyNewStyle, ..."
)
```

2. **Update Prompt** (`creative_talent_scribe.py`):
```python
## 1. Artistic Styles
- **MyNewStyle**: Description of visual indicators
```

3. **Re-run Ingestion**: New tags will appear in outputs

### Custom Segment Length
```python
processor.preprocess_video(
    segment_length=15,  # 15-second chunks
    fps=2.0             # 2 frames/second
)
```

---

## Contributing

### Code Standards
- **Type Hints**: All functions must include return types
- **Async Best Practices**: Use `asyncio.gather()` for parallelism
- **Error Handling**: Wrap Azure calls in try/except with logging

### Testing
Run the full test suite:
```bash
python test_connections.py
python test_video_pipeline.py
```

---

## License

Proprietary - 19th & Park / Support Partners Q4 Project

---

## Support

For issues or questions:
1. Check [Troubleshooting](#troubleshooting) section
2. Review debug files: `*_system.txt`, `*_user.txt`, `*_response.txt`
3. Enable verbose logging: `logging.basicConfig(level=logging.DEBUG)`

---

**Last Updated**: December 4, 2025  
**Version**: 2.0 (Responses API Migration Complete)
