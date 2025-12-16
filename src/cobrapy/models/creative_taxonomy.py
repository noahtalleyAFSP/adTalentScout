import json
from typing import List, Literal
from pydantic import BaseModel, Field

# 1. Artistic Qualities (Appendix B)
ArtisticStyle = Literal[
    "Documentary", "Luxury", "Emotional", "Youthful", "Action", 
    "Comedic", "Cinematic", "Naturalistic", "Music-driven", "Retro", 
    "Anthemic", "Dialogue-Driven", "Authentic", "UGC Style", 
    "Cinematic Honesty", "Brand Lifestyle", "Food", "Tabletop"
]

# 2. Technical Qualities (Appendix B)
TechnicalQuality = Literal[
    "Handheld camera work",
    "Studio lighting setups",
    "Slow-motion photography",
    "Fast handheld and punch-ins",
    "VFX-heavy post-production",
    "Static camera + quick crash zooms",
    "Crane shots / Anamorphic",
    "Available light shooting",
    "Whip pans / Matched cuts",
    "Lens flares / Haze / Steadicam drift",
    "In-Camera magic",
    "Camera flips and moves",
    "Handheld and dynamic camera work",
    "Split screen",
    "First person point of view"
]

# 3. Industry Experience (Appendix B)
IndustryExperience = Literal[
    "Automotive", "Technology & Electronics", "Retail & E-commerce", 
    "Food & Beverage", "Fashion & Apparel", "Healthcare & Pharmaceuticals", 
    "Financial Services & Insurance", "Entertainment & Media", 
    "Travel & Hospitality", "Beauty & Personal Care", "Real Estate", 
    "Non-Profit & Public Sector", "Consumer Packaged Goods (CPG)", 
    "Sports & Fitness", "Telecommunications", "Home & Lifestyle Products", 
    "Education", "Energy & Utilities"
]

# New Helper Class
class TagWithConfidence(BaseModel):
    tag: str
    confidence: float = Field(..., description="0.0 to 1.0 certainty score")
    evidence: str = Field(..., description="Brief visual/audio evidence (e.g. 'High tempo audio', 'Shaky cam at 00:04')")

class DirectorReelAnalysis(BaseModel):
    model_config = {"extra": "forbid"}
    
    reasoning: str = Field(..., description="Overall summary of the analysis logic.")
    
    artistic_qualities: List[TagWithConfidence] = Field(
        default=[], description="Artistic styles with confidence scores."
    )
    technical_qualities: List[TagWithConfidence] = Field(
        default=[], description="Technical execution styles with confidence scores."
    )
    industry_experience: List[TagWithConfidence] = Field(
        default=[], description="Relevant industries with confidence scores."
    )

    @classmethod
    def get_json_schema(cls):
        return json.dumps(cls.model_json_schema(), indent=2)