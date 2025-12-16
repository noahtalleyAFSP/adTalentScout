# File: src/cobrapy/analysis/audio_analyzer.py

import os
import logging
import numpy as np
import librosa
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Any

# Try importing transformers for CLAP
try:
    from transformers import ClapModel, ClapProcessor
    import torch
    CLAP_AVAILABLE = True
except ImportError:
    CLAP_AVAILABLE = False

logger = logging.getLogger(__name__)

@dataclass
class AudioAnalysisResult:
    tempo: float
    beat_strength: float
    speech_ratio: float
    bass_ratio: float
    treble_ratio: float
    dynamic_intensity: float
    is_music_driven: bool
    is_dialogue_driven: bool
    is_fx_driven: bool
    semantic_tags: List[Dict[str, float]] 

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

class AudioAnalyzer:
    def __init__(self, use_clap: bool = True):
        self.use_clap = use_clap and CLAP_AVAILABLE
        self.clap_model = None
        self.clap_processor = None
        
        self.clap_prompts = [
            "Clear spoken dialogue, interview",
            "Upbeat energetic pop music, youthful",
            "Sad emotional piano music, cinematic",
            "Fast paced action music, drums, intense",
            "Horror, ominous bass, suspense, tension", 
            "High pitched screeching, jumpscare",      
            "Ambient noise, nature sounds",
            "Heavy bass, rhythmic beat, club music",
            "Silence"
        ]
        
        if self.use_clap:
            logger.info("Loading CLAP model (laion/clap-htsat-unfused)...")
            try:
                self.clap_model = ClapModel.from_pretrained("laion/clap-htsat-unfused")
                self.clap_processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
            except Exception as e:
                logger.error(f"Failed to load CLAP: {e}. Semantic tagging disabled.")
                self.use_clap = False

    def analyze_audio(self, audio_path: str) -> Optional[AudioAnalysisResult]:
        if not audio_path or not os.path.exists(audio_path):
            logger.warning(f"Audio path not found: {audio_path}")
            return None
        
        try:
            logger.info(f"Analyzing audio features for: {os.path.basename(audio_path)}")
            
            # Load 60s
            y, sr = librosa.load(audio_path, sr=48000, duration=60) 
            if len(y) == 0: return None

            # --- RHYTHM ---
            onset_env = librosa.onset.onset_strength(y=y, sr=sr)
            
            # ROBUST FIX: Try new API (feature.tempo), fallback to old (beat.tempo)
            try:
                # Librosa 0.10+ standard
                tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
            except AttributeError:
                # Librosa 0.9.x and older
                tempo = librosa.beat.tempo(onset_envelope=onset_env, sr=sr)
            
            if isinstance(tempo, np.ndarray): tempo = tempo[0]
            beat_strength = np.mean(onset_env)

            # --- FREQUENCY BANDS ---
            S = np.abs(librosa.stft(y))
            bass_idx = int(250 / (sr / 2048))
            treble_idx = int(2000 / (sr / 2048))
            
            total_energy = np.sum(S) + 1e-6 
            bass_energy = np.sum(S[:bass_idx, :])
            treble_energy = np.sum(S[treble_idx:, :])
            
            bass_ratio = float(bass_energy / total_energy)
            treble_ratio = float(treble_energy / total_energy)

            # --- DYNAMICS ---
            rms = librosa.feature.rms(y=y)[0]
            dynamic_intensity = float(np.std(rms) / (np.mean(rms) + 1e-6))

            # --- SPEECH ---
            zcr = np.mean(librosa.feature.zero_crossing_rate(y=y))
            flatness = np.mean(librosa.feature.spectral_flatness(y=y))
            speech_score = (zcr * 10) - (flatness * 2)
            speech_ratio = float(np.clip(speech_score, 0, 1))

            # --- LOGIC GATES ---
            is_dialogue_driven = (speech_ratio > 0.5)

            is_music_driven = (beat_strength > 1.0) or \
                              (bass_ratio > 0.35 and speech_ratio < 0.3)

            is_heavy_bass = bass_ratio > 0.30
            is_high_treble = treble_ratio > 0.20
            is_spikey = dynamic_intensity > 0.4
            
            is_fx_driven = (not is_dialogue_driven) and \
                           (is_heavy_bass or is_high_treble or is_spikey)

            # --- CLAP ---
            clap_results = []
            if self.use_clap:
                inputs = self.clap_processor(
                    text=self.clap_prompts, 
                    audios=y, 
                    return_tensors="pt", 
                    sampling_rate=48000, 
                    padding=True
                )
                with torch.no_grad():
                    outputs = self.clap_model(**inputs)
                
                probs = outputs.logits_per_audio.softmax(dim=1)
                for i, score in enumerate(probs[0]):
                    if score > 0.15: 
                        clap_results.append({
                            "tag": self.clap_prompts[i], 
                            "score": round(float(score), 2)
                        })
                clap_results = sorted(clap_results, key=lambda x: x['score'], reverse=True)

            return AudioAnalysisResult(
                tempo=float(tempo),
                beat_strength=float(beat_strength),
                speech_ratio=float(speech_ratio),
                bass_ratio=float(bass_ratio),
                treble_ratio=float(treble_ratio),
                dynamic_intensity=float(dynamic_intensity),
                is_music_driven=bool(is_music_driven),
                is_dialogue_driven=bool(is_dialogue_driven),
                is_fx_driven=bool(is_fx_driven),
                semantic_tags=clap_results
            )

        except Exception as e:
            logger.error(f"Audio analysis failed: {e}")
            return None