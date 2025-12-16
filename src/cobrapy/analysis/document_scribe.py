from pydantic import BaseModel, Field
from typing import List
import json

class DirectorResumeAnalysis(BaseModel):
    director_name: str = Field(..., description="Name of the director found in the document")
    years_experience: str = Field(..., description="Estimated years of experience or seniority level")
    
    # --- UPDATED: STRICTER DEFINITION ---
    previous_brands: List[str] = Field(
        default=[], 
        description="List of commercial brand names or advertising clients (e.g. Nike, Apple, BMW). EXCLUDE: Universities, Film Festivals (e.g. Sundance), Grants, Awards bodies, and single generic words."
    )
    
    awards: List[str] = Field(default=[], description="List of awards or recognitions")
    
    # --- ALIGNMENT WITH APPENDIX B ---
    industries: List[str] = Field(
        default=[], 
        description="Select applicable industries from: Automotive, Technology, Retail, Food & Beverage, Fashion, Healthcare, Financial, Entertainment, Travel, Beauty, Real Estate, Non-Profit, CPG, Sports, Telecom, Home, Education, Energy."
    )
    
    artistic_qualities: List[str] = Field(
        default=[], 
        description="Style keywords mentioned in text (e.g., Documentary, Luxury, Emotional, Youthful, Action, Comedic, Cinematic, Naturalistic, Music-driven, Retro, Anthemic, Dialogue-Driven, Authentic, UGC Style, Tabletop)."
    )
    
    technical_qualities: List[str] = Field(
        default=[],
        description="Technical skills mentioned in text (e.g., Handheld, Studio lighting, Slow-motion, VFX, Crane shots, Anamorphic, Tabletop, Stop motion)."
    ) 
    # ---------------------------------

    @classmethod
    def get_json_schema(cls):
        return json.dumps(cls.model_json_schema(), indent=2)

class DocumentScribeConfig:
    name = "DocumentScribe"
    results_template = DirectorResumeAnalysis.get_json_schema()
    
    # --- UPDATED: EXPLICIT CLEANING INSTRUCTIONS ---
    system_prompt = f"""
    You are an expert Talent Scout analyzing a Director's resume or bio.
    
    JOB:
    Extract structured data from the text using the schema below.
    
    CRITICAL RULES FOR BRANDS:
    1. 'previous_brands' must ONLY contain commercial paying clients (e.g., Coke, Google).
    2. DO NOT include Film Festivals (Sundance, Tribeca, Cannes) as brands.
    3. DO NOT include Universities (NYU, USC) or Grants (Ford Foundation).
    4. DO NOT include single generic words (e.g., "Topic", "Feature", "Work") unless clearly a brand name.
    
    STYLE MAPPING:
    Map the director's described style to the standardized tags in the schema (industries, artistic_qualities, technical_qualities).
    
    JSON Output Schema:
    {results_template}
    """