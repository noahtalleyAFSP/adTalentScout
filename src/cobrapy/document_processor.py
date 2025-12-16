import os
import json
import logging
from azure.ai.formrecognizer import DocumentAnalysisClient
from azure.core.credentials import AzureKeyCredential
from src.cobrapy.cobra_utils import call_llm_with_reasoning

# --- NEW IMPORT: Use the formal schema/config ---
from src.cobrapy.analysis.document_scribe import DocumentScribeConfig

class DocumentProcessor:
    def __init__(self, env):
        self.env = env
        self.client = self._init_client()

    def _init_client(self):
        try:
            endpoint = self.env.doc_intel.endpoint or os.getenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT")
            
            key = None
            if hasattr(self.env.doc_intel, 'api_key'):
                key = self.env.doc_intel.api_key
            elif hasattr(self.env.doc_intel, 'key'):
                key = self.env.doc_intel.key
            
            if hasattr(key, 'get_secret_value'):
                key = key.get_secret_value()

            if not key:
                key = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_KEY")

            if not endpoint or not key:
                logging.warning("Azure Document Intelligence config missing. Only .txt files will work.")
                return None

            return DocumentAnalysisClient(
                endpoint=endpoint, 
                credential=AzureKeyCredential(key)
            )

        except Exception as e:
            logging.error(f"Failed to initialize Document Intelligence Client: {e}")
            return None

    async def extract_text_with_azure(self, file_path):
        """
        Smart extraction: 
        - Reads .txt files locally (Bypasses Azure).
        - Sends PDF/Images to Azure.
        """
        ext = os.path.splitext(file_path)[1].lower()
        
        # --- PATH A: LOCAL TEXT ---
        if ext == '.txt':
            logging.info(f"   [LOCAL] Reading text file directly: {os.path.basename(file_path)}")
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
            except UnicodeDecodeError:
                with open(file_path, 'r', encoding='latin-1') as f:
                    return f.read()

        # --- PATH B: AZURE PDF/IMAGE ---
        if not self.client:
            raise ValueError("Document Intelligence Client is not initialized (Required for PDF/Images).")

        try:
            logging.info(f"   [AZURE] Sending to Document Intelligence: {os.path.basename(file_path)}")
            with open(file_path, "rb") as f:
                poller = self.client.begin_analyze_document(
                    model_id="prebuilt-read", 
                    document=f
                )
                result = poller.result()

            full_text = []
            for page in result.pages:
                for line in page.lines:
                    full_text.append(line.content)
            
            return "\n".join(full_text)

        except Exception as e:
            logging.error(f"Error processing document {file_path}: {e}")
            raise e

    async def analyze_document_async(self, file_path):
        logging.info(f"Analyzing document: {file_path}")
        
        # 1. Extract Raw Text
        try:
            raw_text = await self.extract_text_with_azure(file_path)
            if not raw_text:
                return {"error": "No text extracted"}
        except Exception as e:
            logging.error(f"Extraction failed: {e}")
            return {"error": str(e)}

        # 2. LLM Analysis using DocumentScribeConfig
        # The System Prompt in DocumentScribeConfig already contains the JSON Schema
        system_prompt = DocumentScribeConfig.system_prompt
        
        # Pass the extracted text in the user prompt
        user_prompt = f"""
        Here is the raw text extracted from the document:

        {raw_text[:25000]} 
        
        Extract the data exactly according to the JSON schema provided in your instructions.
        """

        try:
            response = call_llm_with_reasoning(
                deployment=self.env.vision.deployment,
                system_message=system_prompt,
                user_prompt=user_prompt,
                api_key=self.env.vision.api_key.get_secret_value(),
                azure_endpoint=self.env.vision.endpoint,
                reasoning_effort="high",
                verbosity="low"
            )

            content = str(response).strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            
            # Parse JSON
            parsed_data = json.loads(content)
            
            # --- UPDATED MAPPING LAYER ---
            # 1. Map Industries -> specialties (for backward compat if needed)
            parsed_data["specialties"] = parsed_data.get("industries", [])
            # 2. Map Brands
            parsed_data["brands_worked_with"] = parsed_data.get("previous_brands", [])
            # 3. Pass through new Appendix B tags
            parsed_data["artistic_qualities"] = parsed_data.get("artistic_qualities", [])
            parsed_data["technical_qualities"] = parsed_data.get("technical_qualities", [])
            parsed_data["summary"] = f"Experience: {parsed_data.get('years_experience')}. Awards: {', '.join(parsed_data.get('awards', []))}"
            return parsed_data

        except Exception as e:
            logging.error(f"LLM Analysis failed: {e}")
            return {
                "error": "LLM Parsing Failed",
                "raw_text_preview": raw_text[:200]
            }