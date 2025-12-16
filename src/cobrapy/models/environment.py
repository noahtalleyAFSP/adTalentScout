import os
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import SecretStr, model_validator, Field


class GPTVision(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AZURE_OPENAI_GPT_VISION_",
        extra="ignore",
    )

    endpoint: str
    api_key: SecretStr
    api_version: str
    deployment: str

    @model_validator(mode="before")
    def check_missing_fields(cls, values):
        missing_fields = [field for field in cls.model_fields if field not in values]
        if missing_fields:
            missing_with_prefix = [
                f"{cls.model_config['env_prefix']}{field.upper()}"
                for field in missing_fields
            ]
            raise ValueError(
                f"Missing environment variables: {', '.join(missing_with_prefix)}. Please set these environment variables before proceeding."
            )
        return values


class Whisper(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AZURE_OPENAI_WHISPER_",
        extra="ignore",
    )

    endpoint: str
    api_key: SecretStr
    api_version: str
    deployment: str

    @model_validator(mode="before")
    def check_missing_fields(cls, values):
        missing_fields = [field for field in cls.model_fields if field not in values]
        if missing_fields:
            missing_with_prefix = [
                f"{cls.model_config['env_prefix']}{field.upper()}"
                for field in missing_fields
            ]
            raise ValueError(
                f"Missing environment variables: {', '.join(missing_with_prefix)}. Please set these environment variables before proceeding."
            )
        return values


# --- BATCH SPEECH SECTION ---
class AzureBatchSpeechConfig(BaseSettings):
    """
    Configuration for Azure Batch Speech to Text API (for diarization)
    """
    speech_key: SecretStr = Field(default_factory=lambda: os.getenv("AZURE_SPEECH_KEY"))
    speech_region: str = Field(default_factory=lambda: os.getenv("AZURE_SPEECH_REGION"))
    storage_connection_string: SecretStr = Field(default_factory=lambda: os.getenv("AZURE_STORAGE_CONNECTION_STRING"))
    storage_container_name: str = Field(default_factory=lambda: os.getenv("AZURE_STORAGE_CONTAINER_NAME", "videoscribetranscription"))

    @model_validator(mode="after")
    def check_missing_fields(self):
        missing = []
        if not self.speech_key or not self.speech_key.get_secret_value():
            missing.append("AZURE_SPEECH_KEY")
        if not self.speech_region:
            missing.append("AZURE_SPEECH_REGION")
        if not self.storage_connection_string or not self.storage_connection_string.get_secret_value():
            missing.append("AZURE_STORAGE_CONNECTION_STRING")
        if not self.storage_container_name:
            missing.append("AZURE_STORAGE_CONTAINER_NAME")
            
        if missing:
            raise ValueError(
                f"Missing environment variables for Batch Transcription: {', '.join(missing)}. Please set these in your .env file."
            )
        return self


# --- NEW: DOCUMENT INTELLIGENCE SECTION ---
class AzureDocIntelConfig(BaseSettings):
    """
    Configuration for Azure Document Intelligence (for Resumes/Bios)
    """
    model_config = SettingsConfigDict(
        env_prefix="AZURE_DOCUMENT_INTELLIGENCE_",
        extra="ignore",
    )

    endpoint: str
    key: SecretStr

    @model_validator(mode="before")
    def check_missing_fields(cls, values):
        missing_fields = [field for field in cls.model_fields if field not in values]
        if missing_fields:
            missing_with_prefix = [
                f"{cls.model_config['env_prefix']}{field.upper()}"
                for field in missing_fields
            ]
            raise ValueError(
                f"Missing environment variables: {', '.join(missing_with_prefix)}. Please set these environment variables before proceeding."
            )
        return values


# --- FACTORY FUNCTIONS ---

def create_gpt_vision():
    """Factory function to create GPTVision only if environment variables are available"""
    try:
        return GPTVision()
    except ValueError:
        return None


def create_whisper():
    """Factory function to create Whisper only if environment variables are available"""
    try:
        return Whisper()
    except ValueError:
        return None


def create_batch_speech():
    """Factory function to create AzureBatchSpeechConfig"""
    try:
        return AzureBatchSpeechConfig()
    except ValueError as e:
        print(f"[WARN] Batch Speech (for diarization) not configured: {e}")
        return None


def create_doc_intel():
    """Factory function to create AzureDocIntelConfig"""
    try:
        return AzureDocIntelConfig()
    except ValueError as e:
        print(f"[WARN] Azure Document Intelligence not configured: {e}")
        return None


# --- MAIN ENVIRONMENT CLASS ---

class CobraEnvironment(BaseSettings):
    """
    A class representing the environment settings for the application.

    Attributes:
        vision (Optional[GPTVision]): An instance of GPTVision for handling vision-related tasks.
        whisper (Optional[Whisper]): An instance of Whisper for handling audio-related tasks.
        batch_speech (Optional[AzureBatchSpeechConfig]): Config for Batch Speech API.
        doc_intel (Optional[AzureDocIntelConfig]): Config for Document Intelligence (OCR).
    """

    vision: Optional[GPTVision] = Field(default_factory=create_gpt_vision)
    whisper: Optional[Whisper] = Field(default_factory=create_whisper)
    batch_speech: Optional[AzureBatchSpeechConfig] = Field(default_factory=create_batch_speech)
    doc_intel: Optional[AzureDocIntelConfig] = Field(default_factory=create_doc_intel)